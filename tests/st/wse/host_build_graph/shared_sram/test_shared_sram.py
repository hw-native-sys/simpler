# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Complete same-domain SRAM/GM visibility through each L2 memory view."""

import json
import os
import selectors
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TaskCompletion, TensorArgType
from simpler.worker import Worker

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L25_CONFIG, build_profile
from tests.st.wse.host_build_graph.scene_helpers import build_callable
from tests.st.wse.host_build_graph.shared_sram import program
from tests.st.wse.host_build_graph.shared_sram.program import upload

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
    pytest.mark.manual(["wsesim"]),
]


def test_all_l2_contexts_map_four_sram_slots_and_home_gm(tmp_path, st_device_ids, st_platform, monkeypatch):
    profile = build_profile(L25_CONFIG, tmp_path / "runtime")
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(profile["lib_dir"]))
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        worker.init()
        memories = [worker.device_memory(worker_id=child) for child in range(4)]
        assert len({device // 4 for device in st_device_ids}) == 1
        for source in sorted(st_device_ids):
            for core in (0, 29):
                addresses = [memory.get_base_addr(deviceid=source, coreid=core) for memory in memories]
                assert len({address.base for address in addresses}) == 1
                assert len({address.nbytes for address in addresses}) == 1
                assert len({address.identity for address in addresses}) == 1
                assert addresses[0].nbytes > 0
            for memory in memories:
                with pytest.raises((ValueError, RuntimeError)):
                    memory.get_base_addr(deviceid=source, coreid=30)
        assert len({memory.get_base_addr(memory="global").base for memory in memories}) == 1
        assert len({memory.get_base_addr(memory="global").identity for memory in memories}) == 1
        other_domain = (st_device_ids[0] // 4 + 1) * 4
        for memory in memories:
            with pytest.raises((ValueError, RuntimeError)):
                memory.get_base_addr(deviceid=other_domain, coreid=0)
    finally:
        worker.close()


def _tensor(args, address, shape, *, output=False, dtype=DataType.FLOAT32):
    args.add_tensor(
        address.tensor(shapes=shape, dtype=dtype), TensorArgType.OUTPUT_EXISTING if output else TensorArgType.INPUT
    )


def _download(worker, address, shape, dtype=np.float32):
    size = int(np.prod(shape)) * np.dtype(dtype).itemsize
    buffer = worker.create_buffer(size)
    try:
        worker.copy_from(buffer, address)
        return np.frombuffer(bytes(buffer.shm.buf), dtype=dtype).reshape(shape)
    finally:
        worker.release_buffer(buffer)


def _assert_exchange_calendars(capture):
    calendars = [json.loads(path.read_text()) for path in capture.rglob("calendar.json")]
    assert len(calendars) == 8, "each Device must receive one complete C++ graph per root submission"
    for calendar in calendars:
        # Neither producer depends on its peer; both second-round producers await consumption.
        assert calendar["waits"] == [[], [], [0, 1], [2], [3], [4], [4], [5, 6], [7], [8]]
        assert {core for core, tasks in enumerate(calendar["cores"]) if tasks} == {0, 29}
        assert [row["task"] for row in calendar["cores"][0]] == [0, 2, 4, 5, 7, 9]
        assert [row["task"] for row in calendar["cores"][29]] == [1, 3, 6, 8]
        for pe in range(4):
            assert [row["task"] for row in calendar["pes"][0][pe]] == ([0, 2, 4, 5, 7, 9] if pe == 0 else [0, 5])
            assert [row["task"] for row in calendar["pes"][29][pe]] == [1, 3, 6, 8]
    return len(calendars)


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (2, 0, 3, 1)])
def test_two_round_native_pto_all_to_all(tmp_path, st_device_ids, st_platform, monkeypatch, order):
    st_device_ids = [st_device_ids[i] for i in order]
    profile = build_profile(L25_CONFIG, tmp_path / "runtime")
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(profile["lib_dir"]))
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    entry = program.register(worker, st_platform)
    try:
        worker.init()
        template = np.arange(1024, dtype=np.float32).reshape(8, 128)
        binding = program.prepare(worker, template)
        config = CallConfig()
        config.enable_chip_swimlane = 1
        config.output_prefix = str(tmp_path / "capture")

        for run in range(2):
            handle = program.submit(worker, entry, binding, run_id=run, config=config)
            handle.wait(timeout=120)
            for rank in range(4):
                for round_id in range(2):
                    actual = _download(worker, binding.results[rank] + round_id * 24576, (12, 4, 128))
                    for index in range(12):
                        device = st_device_ids[index % 4]
                        core = 0 if index < 4 else 29
                        marker = run * 2000000 + round_id * 1000000 + device * 10000 + core * 1000
                        if index >= 8:
                            marker += 700000
                        half = 0 if index < 4 else 1
                        np.testing.assert_array_equal(actual[index], template[half * 4 : (half + 1) * 4] + marker)
                    observed = _download(worker, binding.observations[rank] + round_id * 320, (4, 10), np.uint64)
                    expected_addresses = [s.base for row in binding.sources for s in row] + [binding.gm.base + 8192, 29]
                    np.testing.assert_array_equal(observed, np.tile(expected_addresses, (4, 1)))
            np.testing.assert_array_equal(_download(worker, binding.counters, (2,), np.uint64), [8 * (run + 1)] * 2)
        dispatches = _assert_exchange_calendars(tmp_path / "capture")
        layouts = [json.loads(path.read_text()) for path in (tmp_path / "capture").rglob("wse_sram.json")]
        assert {layout["device_id"] for layout in layouts} == set(st_device_ids)
        for layout in layouts:
            assert layout["configuration"][:2] == [30, 4]
            assert len(layout["cores"]) == 30
            windows = layout["sram_domain_windows"]
            assert len(windows) == 120
            assert {(entry["device_id"], entry["core"]) for entry in windows} == {
                (device, core) for device in st_device_ids for core in range(30)
            }
            assert layout["global_memory"]["base"] == binding.gm.base - 8192
        (tmp_path / "exchange_evidence.json").write_text(
            json.dumps(
                {
                    "status": "PASS",
                    "devices": st_device_ids,
                    "cores_per_device": 30,
                    "pe_per_core": 4,
                    "source_cores": [0, 29],
                    "whole_input_shape": [8, 128],
                    "input_slicing": "C++ view: rows 0:4 -> Core0, rows 4:8 -> Core29",
                    "device_dispatches": dispatches,
                    "core_tasks_per_device_dispatch": 10,
                    "shared_gm_control_bytes": 16,
                    "group_ids_used": [],
                    "runs": 2,
                    "rounds_per_run": 2,
                    "source_addresses": [[address.base for address in row] for row in binding.sources],
                    "gm_selftest_address": binding.gm.base + 8192,
                    "gm_payload_relay_bytes": 0,
                    "local_input_staging_bytes": 0,
                    "route": "PTO TLOAD from original shared SRAM",
                    "compared_values": 4 * 2 * 2 * 12 * 4 * 128,
                    "reuse_dependency": "all consumers round 0 -> all producers round 1",
                },
                indent=2,
            )
            + "\n"
        )
    finally:
        worker.close()


def test_local_allocations_are_shared_atomic_and_revocable(tmp_path, st_device_ids, st_platform, monkeypatch):
    profile = build_profile(L25_CONFIG, tmp_path / "runtime")
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(profile["lib_dir"]))
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        worker.init()
        first, second = [worker.device_memory(worker_id=i) for i in (0, 1)]
        left = first.alloc_local([3, 4], deviceid=st_device_ids[0], shape=(128,), dtype=DataType.FLOAT32)
        right = second.alloc_local([3], deviceid=st_device_ids[0], shape=(128,), dtype=DataType.FLOAT32)
        assert left[0].base % 128 == right[0].base % 128 == 0
        assert right[0].base >= left[0].base + 512
        with pytest.raises((MemoryError, ValueError)):
            first.alloc_local([3, 30], shape=(128,), dtype=DataType.FLOAT32)
        with pytest.raises((MemoryError, ValueError)):
            first.alloc_local([3, 4], shape=(1 << 31,), dtype=DataType.FLOAT32)
        with ThreadPoolExecutor(max_workers=4) as pool:
            concurrent = list(
                pool.map(
                    lambda i: (first if i % 2 else second).alloc_local(
                        [3], deviceid=st_device_ids[0], shape=(128,), dtype=DataType.FLOAT32
                    ),
                    range(16),
                )
            )
        assert len({item[0].base for item in concurrent}) == 16
        first.free_local(tuple(address for item in concurrent for address in item))
        old_base = right[0].base
        # The releasing view is child 1, but copies use child 0's native queue.
        owner_lock = worker._child_prov_worker_lock(0)
        drop = worker._drop_device_alloc

        def check_serialized(identity):
            assert owner_lock.locked()
            drop(identity)

        with monkeypatch.context() as patch:
            patch.setattr(worker, "_drop_device_alloc", check_serialized)
            second.free_local(right)
        reused = first.alloc_local([3], shape=(128,), dtype=DataType.FLOAT32)
        assert reused[0].base == old_base
        assert reused[0].identity != right[0].identity
        with pytest.raises(ValueError):
            second.free_local(right)
        first.free_local(left + reused)
    finally:
        worker.close()


def test_peer_input_binding_preserves_identity_and_reserves_live_range(
    tmp_path, st_device_ids, st_platform, monkeypatch
):
    from tests.st.wse.host_build_graph.dsv41.common.host_binding import bind_input  # noqa: PLC0415

    profile = build_profile(L25_CONFIG, tmp_path / "runtime")
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(profile["lib_dir"]))
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        worker.init()
        producer, consumer = [worker.device_memory(worker_id=i) for i in (0, 1)]
        origin = producer.get_base_addr(coreid=3)
        tensor = origin.tensor(shapes=(128,), dtype=DataType.FLOAT32)
        bound = bind_input(consumer, tensor, shape=(128,), dtype=DataType.FLOAT32)
        assert bound is tensor
        assert bound.buffer.identity == tensor.buffer.identity
        allocated = consumer.alloc_local([3], deviceid=st_device_ids[0], shape=(128,), dtype=DataType.FLOAT32)
        assert allocated[0].base >= origin.base + 512
        scalar_window = producer.get_base_addr(coreid=4)
        scalar = scalar_window.tensor(shapes=(1,), dtype=DataType.FLOAT32)
        assert bind_input(consumer, scalar, shape=(1,), dtype=DataType.FLOAT32) is scalar
        aligned = consumer.alloc_local([4], deviceid=st_device_ids[0], shape=(128,), dtype=DataType.FLOAT32)
        assert aligned[0].base % 128 == 0
        assert aligned[0].base >= scalar_window.base + 4
        consumer.free_local(aligned)
        with pytest.raises(ValueError):
            bind_input(consumer, tensor, shape=(64,), dtype=DataType.FLOAT32)
        host = np.arange(128, dtype=np.float32)
        pending = bind_input(consumer, host, shape=(128,), dtype=DataType.FLOAT32)
        assert pending["source"] is host
        assert set(pending) == {"source", "shape", "dtype", "strides"}
        consumer.free_local(allocated)
    finally:
        worker.close()


def test_live_peer_source_cannot_be_freed_until_all_consumers_retire(tmp_path, st_device_ids, st_platform, monkeypatch):
    profile = build_profile(L25_CONFIG, tmp_path / "runtime")
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(profile["lib_dir"]))
    directory = Path(__file__).parent / "kernels"
    callable_ = build_callable(
        st_platform,
        directory,
        "hold_orch.cpp",
        [D.IN, D.OUT, D.SCALAR, D.SCALAR],
        [("hold.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR])],
    )
    arrival_read, arrival_write = os.pipe()
    gate_read, gate_write = os.pipe()
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    handle = worker.register(callable_)
    try:
        worker.init()
        memories = [worker.device_memory(worker_id=i) for i in range(4)]
        allocation = memories[0].alloc_local([0], shape=(128,), dtype=DataType.FLOAT32)
        source = allocation[0]
        data = np.arange(128, dtype=np.float32) + 831
        upload(worker, source, data)
        outputs = [m.get_base_addr(coreid=29) for m in memories]

        def pipeline(orch, _args, _config):
            for rank in range(4):
                args = TaskArgs()
                _tensor(args, source, (128,))
                _tensor(args, outputs[rank], (128,), output=True)
                args.add_scalar(arrival_write)
                args.add_scalar(gate_read)
                orch.submit_next_level(handle, args, worker=rank)

        run = worker.submit(worker.register(pipeline, kind="orch"))
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(arrival_read, selectors.EVENT_READ)
                received = b""
                while len(received) < 4:
                    assert selector.select(timeout=30), "a consumer did not reach its explicit gate"
                    received += os.read(arrival_read, 4 - len(received))
                assert received == b"RRRR"
            with pytest.raises(RuntimeError, match="in.flight"):
                memories[0].free_local(allocation)
        finally:
            os.write(gate_write, b"GGGG")
        run.wait(timeout=60)
        for output in outputs:
            np.testing.assert_array_equal(_download(worker, output, (128,)), data)
        stale = source.tensor(shapes=(128,), dtype=DataType.FLOAT32)
        memories[0].free_local(allocation)
        with pytest.raises(ValueError):
            memories[1].bind_input(stale, shape=(128,), dtype=DataType.FLOAT32)
    finally:
        worker.close()
        for fd in (arrival_read, arrival_write, gate_read, gate_write):
            os.close(fd)


def test_automatic_peer_dependencies_and_explicit_last_reader_reuse(tmp_path, st_device_ids, st_platform, monkeypatch):
    profile = build_profile(L25_CONFIG, tmp_path / "runtime")
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(profile["lib_dir"]))
    directory = Path(__file__).parent / "kernels"
    callable_ = build_callable(
        st_platform,
        directory,
        "hold_orch.cpp",
        [D.IN, D.OUT, D.SCALAR, D.SCALAR],
        [("hold.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR])],
    )
    arrivals = [os.pipe() for _ in range(4)]
    gates = [os.pipe() for _ in range(4)]
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    handle = worker.register(callable_)

    def arrived(index):
        with selectors.DefaultSelector() as selector:
            selector.register(arrivals[index][0], selectors.EVENT_READ)
            assert selector.select(timeout=30), f"native task {index} did not reach its gate"
            assert os.read(arrivals[index][0], 1) == b"R"

    try:
        worker.init()
        memories = [worker.device_memory(worker_id=index) for index in range(4)]
        source = memories[0].alloc_local([29], shape=(128,), dtype=DataType.FLOAT32)
        source_alias = memories[3].get_base_addr(deviceid=st_device_ids[0], coreid=29)
        assert source_alias.base == source[0].base and source_alias.identity != source[0].identity
        outputs = [memories[index].alloc_local([29], shape=(128,), dtype=DataType.FLOAT32)[0] for index in (3, 1)]
        gm = memories[0].get_base_addr(memory="global")
        config = CallConfig()
        config.enable_chip_swimlane = 1

        def args(input_address, output_address, index):
            value = TaskArgs()
            _tensor(value, input_address, (128,))
            _tensor(value, output_address, (128,), output=True)
            value.add_scalar(arrivals[index][1])
            value.add_scalar(gates[index][0])
            return value

        def pipeline(orch, _args, _config):
            orch.submit_next_level(handle, args(gm, source[0], 0), config, worker=0, completion=complete[0])
            readers = []
            for index, target in enumerate((3, 1), 1):
                # No add_dep(producer): source geometry must provide this edge.
                readers.append(
                    orch.submit_next_level(
                        handle,
                        args(source_alias, outputs[index - 1], index),
                        config,
                        worker=target,
                        completion=complete[index],
                    )
                )
            reuse = args(gm + 512, source[0], 3)
            for reader in readers:
                reuse.add_dep(reader)
            orch.submit_next_level(handle, reuse, config, worker=0, completion=complete[3])

        pipeline_entry = worker.register(pipeline, kind="orch")
        for iteration in range(2):
            expected = np.arange(128, dtype=np.float32) + 31 + iteration * 1000
            replacement = expected + 500
            upload(worker, gm, expected)
            upload(worker, gm + 512, replacement)
            complete = [TaskCompletion() for _ in range(4)]
            config.output_prefix = str(tmp_path / f"run-{iteration}")
            run = worker.submit(pipeline_entry)
            try:
                arrived(0)
                assert not complete[0].done
                os.write(gates[0][1], b"G")
                arrived(1)
                arrived(2)
                assert complete[0].wait(timeout=30)
                assert not complete[3].done
                with pytest.raises(RuntimeError, match="in.flight"):
                    memories[0].free_local(source)
                os.write(gates[1][1], b"G")
                assert complete[1].wait(timeout=30)
                assert not complete[2].done and not complete[3].done
                os.write(gates[2][1], b"G")
                arrived(3)
                assert complete[2].wait(timeout=30)
                os.write(gates[3][1], b"G")
                run.wait(timeout=120)
            finally:
                for _read, write in gates:
                    os.write(write, b"G")
            for output in outputs:
                np.testing.assert_array_equal(_download(worker, output, (128,)), expected)
            np.testing.assert_array_equal(_download(worker, source[0], (128,)), replacement)
            # Drain the cleanup tokens before the next deliberate gating round.
            for read, _write in gates:
                assert os.read(read, 1) == b"G"
        memories[0].free_local(source)
    finally:
        worker.close()
        for pipe in arrivals + gates:
            for descriptor in pipe:
                os.close(descriptor)


def test_standalone_l2_reads_own_sram_and_rejects_unstarted_peers(tmp_path, st_device_ids, st_platform, monkeypatch):
    profile = build_profile(L25_CONFIG, tmp_path / "runtime")
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(profile["lib_dir"]))
    directory = Path(__file__).parent / "kernels"
    callable_ = build_callable(
        st_platform,
        directory,
        "exchange_orch.cpp",
        [D.IN] * 9 + [D.OUT] * 2,
        [("exchange.cpp", [D.IN] * 9 + [D.OUT] * 2)],
    )
    selected = st_device_ids[0] // 4 * 4 + 2
    devices = list(range(selected // 4 * 4, selected // 4 * 4 + 4))
    worker = Worker(WorkerSpec(2, device_id=selected), platform=st_platform, runtime="host_build_graph")
    handle = worker.register(callable_)
    try:
        worker.init()
        memory = worker.device_memory()
        template = np.arange(512, dtype=np.float32).reshape(4, 128)
        expected, args = [], TaskArgs()
        for core in (0, 29):
            for slot, device in enumerate(devices):
                if device != selected:
                    with pytest.raises(ValueError):
                        memory.get_base_addr(deviceid=device, coreid=core)
                address = memory.get_base_addr(deviceid=selected, coreid=core) + 8192 + slot * template.nbytes
                data = template + np.float32(10000 * device + 1000 * core)
                upload(worker, address, data)
                _tensor(args, address, (4, 128))
                expected.append(data)
        gm = memory.get_base_addr(memory="global")
        gm_data = np.stack([template + np.float32(10000 * device + 29000 + 700000) for device in devices])
        upload(worker, gm, gm_data)
        _tensor(args, gm, (4, 4, 128))
        result = memory.get_base_addr(coreid=29) + 16384
        observed = memory.get_base_addr(coreid=29) + 131072
        _tensor(args, result, (12, 4, 128), output=True)
        _tensor(args, observed, (4, 10), output=True, dtype=DataType.UINT64)
        worker.run(handle, args)
        np.testing.assert_array_equal(_download(worker, result, (12, 4, 128)), np.stack(expected + list(gm_data)))
        with pytest.raises(ValueError):
            memory.get_base_addr(deviceid=(selected // 4 + 1) * 4, coreid=0)
        own = memory.get_base_addr(coreid=0)
    finally:
        worker.close()
    with pytest.raises(ValueError):
        own.tensor(shapes=(1,), dtype=DataType.FLOAT32)
