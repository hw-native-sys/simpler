# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Hardware ST for examples/workers/l3/multi_chip_dispatch."""

import ctypes
import json
import struct
import sys
from contextlib import ExitStack
from pathlib import Path

import pytest
from simpler.buffer import BackendKind
from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.task_interface import CallConfig, ChipCallable, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from examples.workers.mpi_chip_application import run_chip_application

from .main import N_COLS, N_ROWS, build_chip_callable, run


@pytest.mark.platforms(["a2a3sim", "a2a3", "a5sim", "a5"])
@pytest.mark.manual(["a2a3sim", "a5sim", "a2a3", "a5"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
def test_multi_chip_dispatch(st_platform, st_device_ids):
    assert run(st_platform, st_device_ids) == 0


@pytest.mark.manual(["a5"])
@pytest.mark.platforms(["a2a3sim", "a5sim", "a5"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
def test_mpi_chips_compute_from_heap_slices(st_platform, st_device_ids, tmp_path):
    from multiprocessing.shared_memory import SharedMemory  # noqa: PLC0415

    topology = MpiDirectTopology.local(st_platform, device_ids=st_device_ids, num_sub_workers=1)
    chip = build_chip_callable(st_platform)
    names_path = tmp_path / "heap-names"
    module = "examples.workers.l3.multi_chip_dispatch.test_multi_chip_dispatch"
    for _ in range(3 if st_platform == "a5" else 1):
        if st_platform == "a5":
            assert (
                run_supervisor(
                    MpiDirectTopology.local(st_platform, device_id=st_device_ids[0]),
                    f"{module}:_initialize_single_chip",
                    controller_entry="app",
                )
                == 0
            )
        reports = {}
        assert (
            run_chip_application(
                topology,
                f"{module}:_check_mpi_heap_slices",
                chip,
                app_args=(str(names_path),),
                cleanup_reports=reports,
            )
            == 0
        )
        assert set(reports) == {0, 1, 2, 3}
        assert reports[3].role == "SUB" and reports[3].worker_id == 0
        assert all(report.sequence == 2 and report.cleanup == "succeeded" for report in reports.values())
        names = names_path.read_text().splitlines()
        assert names
        for name in names:
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=name)


def _initialize_single_chip():
    Worker.current()


def _check_mpi_heap_slices():
    count = N_ROWS * N_COLS
    inputs = [struct.pack(f"{count}f", *(float(i + offset) for i in range(count))) for offset in (0, 3, 7)]
    expected = [struct.pack(f"{count}f", *(float(2 * i + offset) for i in range(count))) for offset in (3, 7)]
    guard = b"\xa5" * 64

    def verify(args):
        assert bytes(args[0].buffer) == expected[0]
        assert bytes(args[1].buffer) == expected[1]
        assert bytes(args[2].buffer) == bytes(args[3].buffer) == guard
        struct.pack_into("i", args[4].buffer, 0, 1)

    worker = Worker.current()
    chip_handle = worker.register(ChipCallable.from_bytes(Path(sys.argv[1]).read_bytes()))
    verify_handle = worker.register(verify)
    names = set()
    result = worker.create_buffer(4)
    assert result.shm is not None and result.shm.buf is not None
    try:

        def graph(orch, _args, config):
            before = orch.alloc((16,), DataType.FLOAT32)
            a, b0, b1, out0, out1 = [orch.alloc((N_ROWS, N_COLS), DataType.FLOAT32) for _ in range(5)]
            after = orch.alloc((16,), DataType.FLOAT32)
            for slab in (before, after):
                ctypes.memmove(slab.base, guard, len(guard))
            for slab, payload in zip((a, b0, b1), inputs):
                ctypes.memmove(slab.base, payload, len(payload))
            for index, (b, output) in enumerate(zip((b0, b1), (out0, out1))):
                assert output.backend_kind == BackendKind.NAMED_SHM_SLICE
                assert int.from_bytes(output.body[:8], "little") > 0
                names.add(output.body[8:].decode("ascii"))
                ctypes.memset(output.base, 0, output.nbytes)
                args = TaskArgs()
                args.add_tensor(a.tensor((N_ROWS, N_COLS), DataType.FLOAT32), TensorArgType.INPUT)
                args.add_tensor(b.tensor((N_ROWS, N_COLS), DataType.FLOAT32), TensorArgType.INPUT)
                args.add_tensor(output.tensor((N_ROWS, N_COLS), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
                orch.submit_next_level(chip_handle, args, config, worker=index)
            args = TaskArgs()
            for slab in (out0, out1, before, after):
                args.add_tensor(slab.tensor((slab.nbytes // 4,), DataType.FLOAT32), TensorArgType.INPUT)
            args.add_tensor(result.tensor((1,), DataType.INT32), TensorArgType.OUTPUT_EXISTING)
            orch.submit_sub(verify_handle, args)

        for _ in range(3):
            result.shm.buf[:4] = b"\0" * 4
            worker.run(graph, config=CallConfig())
            assert struct.unpack_from("i", result.shm.buf)[0] == 1
        Path(sys.argv[2]).write_text("\n".join(sorted(names)))
    finally:
        worker.release_buffer(result)


@pytest.mark.platforms(["a2a3sim", "a5sim", "a2a3", "a5"])
@pytest.mark.manual(["a2a3", "a5"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
def test_mpi_flush_publishes_both_chips_and_runs(st_platform, st_device_ids, tmp_path):
    topology = MpiDirectTopology.local(st_platform, device_ids=st_device_ids, collect_across_runs=True)
    reports = {}
    assert (
        run_chip_application(
            topology,
            "examples.workers.l3.multi_chip_dispatch.test_multi_chip_dispatch:_capture_two_runs",
            build_chip_callable(st_platform),
            app_args=(str(tmp_path),),
            cleanup_reports=reports,
        )
        == 0
    )
    assert set(reports) == {0, 1, 2}
    assert all(report.cleanup == "succeeded" for report in reports.values())
    assert not list(tmp_path.glob(".simpler-dfx-*"))


def _capture_two_runs():
    worker = Worker.current()
    chip = worker.register(ChipCallable.from_bytes(Path(sys.argv[1]).read_bytes()))
    capture_root = Path(sys.argv[2])
    config = CallConfig()
    config.enable_dep_gen = True
    config.output_prefix = str(capture_root)
    shape = (N_ROWS, N_COLS)
    size = N_ROWS * N_COLS * 4
    with ExitStack() as allocations:
        rows = []
        for chip_id in range(2):
            args = TaskArgs()
            for value, direction in (
                (chip_id + 1, TensorArgType.INPUT),
                (2, TensorArgType.INPUT),
                (0, TensorArgType.OUTPUT_EXISTING),
            ):
                backing = worker.create_buffer(size)
                allocations.callback(worker.release_buffer, backing)
                ctypes.memmove(backing.base, struct.pack("f", value) * (N_ROWS * N_COLS), size)
                args.add_tensor(backing.tensor(shape, DataType.FLOAT32), direction)
            rows.append((args, backing))

        def graph(orch, _args, cfg):
            for chip_id, (args, _) in enumerate(rows):
                orch.submit_next_level(chip, args, cfg, worker=chip_id)

        for _ in range(2):
            worker.run(graph, config=config)
        worker.flush_diagnostics(timeout=30)
        for chip_id, (_, out) in enumerate(rows):
            assert ctypes.string_at(out.base, size) == struct.pack("f", chip_id + 3) * (N_ROWS * N_COLS)
            for capture in range(2):
                directory = capture_root / f"rank{chip_id}" / f"d{capture}"
                assert json.loads((directory / "deps.json").read_text())["tasks"]
                assert not (directory / "deps.json.tmp").exists()
