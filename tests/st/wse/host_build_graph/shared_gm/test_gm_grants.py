# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Explicit grant kernel reads, permission admission and stale-capability rejection."""

import json
import os
import selectors
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.buffer import AccessMode
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable

from . import program

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(3, aligned=True),
]


def read(worker, address, nbytes):
    host = worker.create_buffer(nbytes)
    try:
        worker.copy_from(host, address)
        return bytes(host.shm.buf[:nbytes])
    finally:
        worker.release_buffer(host)


@pytest.mark.parametrize(
    "mode", [0, 1, 2, 3], ids=["read-reuse-revoke", "write-upgrade", "implicit-query", "foreign-dma"]
)
def test_explicit_cross_domain_gm_grant(tmp_path, st_platform, st_device_ids, mode, capfd):
    devices = [st_device_ids[2], st_device_ids[0], st_device_ids[1]]
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    entry = program.register(worker, st_platform)
    try:
        worker.init()
        expected = np.arange(program.PAGE_WORDS, dtype=np.int32) + 42
        binding = program.prepare(worker, expected, devices)
        config = CallConfig()
        config.enable_chip_swimlane = 2
        original = expected.tobytes()
        previous = None
        for iteration in range(1 if mode else 2):
            config.output_prefix = str(tmp_path / str(iteration))
            if mode:
                with pytest.raises(RuntimeError):
                    program.submit(worker, entry, binding, config, mode=mode).wait(timeout=90)
                errors = capfd.readouterr().err
                if mode == 3:
                    assert "DMA source must fit in home GM" in errors
                elif mode == 1:
                    assert "cannot write a read-only GM grant" in errors
                else:
                    assert "no mapped window covering this tensor" in errors
                assert binding.domain.released and binding.domain.freed
                directory = Path(worker._device_group_directory.name)
                with (directory / "gm").open("rb") as file:
                    file.seek(binding.offset)
                    assert file.read(expected.nbytes) == original
                if mode != 3:
                    for path in tmp_path.rglob("chip_swimlane_records.json"):
                        assert not any(
                            row["kind"] == "KERNEL_BEGIN" for row in json.loads(path.read_text())["pe_records"]
                        )
                return
            program.submit(worker, entry, binding, config).wait(timeout=90)
            alias = binding.domain.member(1).buffers["kv"]
            assert alias.access == AccessMode.READ and alias.nbytes == expected.nbytes
            np.testing.assert_array_equal(
                np.frombuffer(read(worker, binding.output, expected.nbytes), dtype=np.int32), expected
            )
            observation = np.frombuffer(read(worker, binding.observation, 32), dtype=np.uint64)
            assert tuple(observation) == (alias.base, devices[2], 6, 3)
            if previous is not None:
                assert binding.domain is previous
            previous = binding.domain
        old = alias.tensor(shapes=expected.shape, dtype=DataType.INT32)
        args = program.arguments(binding, alias, 0)
        binding.domain.release()
        assert binding.domain.freed

        def stale(orch, _args, _config):
            orch.submit_next_level(entry, args, config, worker=2)

        with pytest.raises((ValueError, RuntimeError), match="live|stale|released"):
            worker.submit(worker.register(stale, kind="orch")).wait(timeout=90)
        with pytest.raises(ValueError):
            TaskArgs().add_tensor(old, TensorArgType.INOUT)
        assert read(worker, binding.source, expected.nbytes) == original
    finally:
        worker.close()


def test_grant_release_drains_a_gated_kernel_before_unmapping(tmp_path, st_platform, st_device_ids):
    directory = Path(__file__).parents[1] / "shared_sram" / "kernels"
    arrival_read, arrival_write = os.pipe()
    gate_read, gate_write = os.pipe()
    worker = Worker(
        WorkerSpec(
            3,
            children=[
                WorkerSpec(2, device_id=device) for device in [st_device_ids[2], st_device_ids[0], st_device_ids[1]]
            ],
        ),
        platform=st_platform,
        runtime="host_build_graph",
    )
    entry = worker.register(
        build_callable(
            st_platform,
            directory,
            "hold_orch.cpp",
            [D.IN, D.OUT, D.SCALAR, D.SCALAR],
            [("hold.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR])],
        )
    )
    saved = []
    try:
        worker.init()
        source = worker.device_memory(worker_id=1).get_base_addr(memory="global") + 2 * program.PAGE_BYTES
        output = worker.device_memory(worker_id=2).alloc_local((29,), shape=(128,), dtype=DataType.FLOAT32)[0]
        values = np.arange(program.PAGE_WORDS, dtype=np.float32) + 871
        host = worker.create_buffer(values.nbytes)
        try:
            host.host_view()[:] = values.tobytes()
            worker.copy_to(source, host)
        finally:
            worker.release_buffer(host)

        def root(orch, _args, _config):
            domain = orch.get_or_allocate_domain(
                name="held-kv",
                members=[1, 2],
                retain_after_run=True,
                bindings={
                    "kv": {"source": source.tensor(shapes=values.shape, dtype=DataType.FLOAT32), "reader_ranks": [1]}
                },
            )
            alias = domain.member(1).buffers["kv"]
            args = TaskArgs()
            args.add_tensor(alias.tensor(shapes=(128,), dtype=DataType.FLOAT32), TensorArgType.INPUT)
            args.add_tensor(output.tensor(shapes=(128,), dtype=DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
            args.add_scalar(arrival_write)
            args.add_scalar(gate_read)
            saved.append((domain, args))
            orch.submit_next_level(entry, args, worker=2)

        run = worker.submit(worker.register(root, kind="orch"))
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(arrival_read, selectors.EVENT_READ)
                assert selector.select(timeout=30), "reader did not reach its explicit pre-load gate"
                assert os.read(arrival_read, 1) == b"R"
            domain, old_args = saved[0]
            domain.release()
            assert domain.released and not domain.freed
            with pytest.raises(RuntimeError, match="released"):
                domain.member(1)
        finally:
            os.write(gate_write, b"G")
        run.wait(timeout=60)
        assert domain.freed
        np.testing.assert_array_equal(np.frombuffer(read(worker, output, 512), dtype=np.float32), values[:128])

        def stale(orch, _args, _config):
            orch.submit_next_level(entry, old_args, worker=2)

        with pytest.raises((ValueError, RuntimeError), match="live|stale|released"):
            worker.submit(worker.register(stale, kind="orch")).wait(timeout=60)
    finally:
        worker.close()
        for fd in (arrival_read, arrival_write, gate_read, gate_write):
            os.close(fd)


def test_grant_configuration_and_reader_permissions_are_immutable(st_platform, st_device_ids):
    devices = [st_device_ids[2], st_device_ids[0], st_device_ids[1]]
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    ) as worker:
        worker.init()
        page, words = program.PAGE_BYTES, program.PAGE_WORDS
        source = worker.device_memory(worker_id=1).get_base_addr(memory="global") + 2 * page
        local = worker.device_memory(worker_id=1).get_base_addr(coreid=6)
        tensor = source.tensor(shapes=(words,), dtype=DataType.INT32)
        original = bytes([0x37]) * page
        host = worker.create_buffer(page)
        try:
            host.host_view()[:] = original
            worker.copy_to(source, host)
        finally:
            worker.release_buffer(host)
        invalid = [
            (dict(source=(source + 4).tensor(shapes=(words,), dtype=DataType.INT32), reader_ranks=[1]), "page-aligned"),
            (dict(source=source.tensor(shapes=(words - 1,), dtype=DataType.INT32), reader_ranks=[1]), "page-aligned"),
            (
                dict(source=source.tensor(shapes=(words // 2,), strides=(2,), dtype=DataType.INT32), reader_ranks=[1]),
                "contiguous",
            ),
            (dict(source=local.tensor(shapes=(words,), dtype=DataType.INT32), reader_ranks=[1]), "home-GM"),
            (dict(source=tensor, reader_ranks=[1], access=AccessMode.WRITE), "read-only"),
            (dict(source=tensor, reader_ranks=[0, 0]), "unique"),
            (dict(source=tensor, reader_ranks=[2]), "indices"),
            (dict(source=tensor, reader_ranks=[True]), "bools"),
        ]

        def reject(orch, _args, _config):
            orch.allocate_domain(name="invalid", members=[1, 2], bindings={"kv": record})

        reject_entry = worker.register(reject, kind="orch")
        for record, message in invalid:
            with pytest.raises(ValueError, match=message):
                worker.submit(reject_entry).wait(timeout=60)
        saved = []

        def bind(orch, _args, _config):
            saved.append(
                orch.get_or_allocate_domain(
                    name="immutable",
                    members=[1, 2],
                    retain_after_run=True,
                    bindings={"kv": dict(source=tensor, reader_ranks=[1])},
                )
            )

        bind_entry = worker.register(bind, kind="orch")
        worker.submit(bind_entry).wait(timeout=60)
        domain = saved[0]
        assert "kv" not in domain.member(0).buffers
        with pytest.raises(KeyError):
            domain.member(0).buffers["kv"]

        def mismatch(orch, _args, _config):
            orch.get_or_allocate_domain(
                name="immutable", members=[1, 2], retain_after_run=True, bindings={"kv": record}
            )

        mismatch_entry = worker.register(mismatch, kind="orch")
        for record in (
            dict(source=(source + page).tensor(shapes=(words,), dtype=DataType.INT32), reader_ranks=[1]),
            dict(source=tensor, reader_ranks=[0]),
        ):
            with pytest.raises(ValueError, match="configuration differs"):
                worker.submit(mismatch_entry).wait(timeout=60)
            assert not domain.released
        assert read(worker, domain.member(1).buffers["kv"], page) == original
        assert read(worker, source, page) == original
        original_ref = domain.ref
        domain.release()
        assert domain.freed
        worker.submit(bind_entry).wait(timeout=60)
        replacement = saved[-1]
        assert replacement is not domain and replacement.ref != original_ref
        assert read(worker, replacement.member(1).buffers["kv"], page) == original
        replacement.release()
        assert replacement.freed


def test_two_granted_pages_keep_distinct_offsets_across_repeated_batches(tmp_path, st_platform, st_device_ids):
    devices = [st_device_ids[2], st_device_ids[0], st_device_ids[1]]
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    entry = program.register(worker, st_platform)
    try:
        worker.init()
        initial = np.arange(program.PAGE_WORDS, dtype=np.int32) + 100
        first = program.prepare(worker, initial, devices)
        memory = worker.device_memory(worker_id=2)
        second = replace(
            first,
            source=first.source + initial.nbytes,
            offset=first.offset + initial.nbytes,
            output=memory.alloc_local((6,), shape=initial.shape, dtype=DataType.INT32)[0],
            observation=memory.alloc_local((6,), shape=(4,), dtype=DataType.UINT64)[0],
        )
        bindings = (first, second)
        domains = []
        old_arguments = []
        capacity = [worker.committed_device_memory(worker_id=child) for child in range(3)]

        def root(orch, _args, _config):
            domain = orch.allocate_domain(
                name="two-pages",
                members=[1, 2],
                bindings={
                    f"page{i}": dict(
                        source=binding.source.tensor(shapes=initial.shape, dtype=DataType.INT32),
                        reader_ranks=[1],
                    )
                    for i, binding in enumerate(bindings)
                },
            )
            domains.append(domain)
            for index, binding in enumerate(bindings):
                alias = domain.member(1).buffers[f"page{index}"]
                args = program.arguments(binding, alias, 0)
                old_arguments.append(args)
                config = CallConfig()
                config.enable_chip_swimlane = 2
                config.output_prefix = str(tmp_path / f"batch{batch}-page{index}")
                orch.submit_next_level(entry, args, config, worker=2)

        root_entry = worker.register(root, kind="orch")
        for batch in range(2):
            expected = [initial + batch * 2000 + page * 700 for page in range(len(bindings))]
            host = worker.create_buffer(initial.nbytes)
            try:
                for binding, values in zip(bindings, expected):
                    host.host_view()[:] = values.tobytes()
                    worker.copy_to(binding.source, host)
            finally:
                worker.release_buffer(host)
            worker.submit(root_entry).wait(timeout=90)
            assert domains[-1].released and domains[-1].freed
            for binding, values in zip(bindings, expected):
                assert read(worker, binding.output, values.nbytes) == values.tobytes()
                assert read(worker, binding.source, values.nbytes) == values.tobytes()
        assert domains[0] is not domains[1]
        assert [worker.committed_device_memory(worker_id=child) for child in range(3)] == capacity

        def stale(orch, _args, _config):
            orch.submit_next_level(entry, old_arguments[0], worker=2)

        with pytest.raises((ValueError, RuntimeError), match="live|stale|released"):
            worker.submit(worker.register(stale, kind="orch")).wait(timeout=60)
    finally:
        worker.close()
