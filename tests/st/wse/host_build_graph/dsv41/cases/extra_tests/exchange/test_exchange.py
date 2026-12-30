# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Byte boundaries of four-PE region gathers."""

from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, DataType, TaskArgs
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.common.communication import indexer_exchange
from tests.st.wse.host_build_graph.dsv41.common.communication.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.shared_gm.test_gm_grants import read

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.device_count(1),
    pytest.mark.runtime("host_build_graph"),
]


def producer_entry(platform, directory, exchange):
    # K consumes the producer first. No K projection or downstream publication is requested.
    (stage,) = exchange.arguments
    args = TaskArgs()
    for i in range(stage.tensor_count()):
        args.add_tensor(stage.tensor(i), stage.tag(i))
    args.add_scalar(1)
    for i in range(stage.scalar_count()):
        args.add_scalar(stage.scalar(i))
    core = indexer_exchange.build_core(platform, build_dir=directory / "exchange")
    source = Path(__file__).parents[3] / "operators/k/kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=directory)
    chip = ChipCallable.build(
        platform=platform,
        signature=[args.direction(i) for i in range(args.tensor_count())] + [D.SCALAR] * args.scalar_count(),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=[(exchange.kernel, core)],
    )
    return chip, args


def test_unaligned_segment_tails(tmp_path, st_device_ids, st_platform):
    (device,) = st_device_ids
    payload = bytes(range(256)) * 3
    expected = bytearray([0xA5] * 1600)
    with Worker(WorkerSpec(2, device_id=device), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        memory = worker.device_memory()
        source, target = memory.alloc_local((0, 36), shape=(1600,), dtype=DataType.UINT8)
        # A valid SRAM address paired with the wrong Core must fail before any upload.
        with pytest.raises(ValueError), SramBinding(worker) as rejected:
            indexer_exchange.prepare(
                rejected,
                [(Endpoint(source, 1, 0, 36, device), Endpoint(target, 1, 0, 36, device))],
                device_ids=(device,),
                kernel=1,
                group=0,
            )

        # The newly allocated target has no live readers. Initialize its guard bytes before binding writes.
        with SramBinding(worker) as initial:
            initial.workspace(
                target.tensor((1600,), DataType.UINT8), child=0, core=36, address=target, data=bytes(expected)
            )
        initial.close()
        spans = [(7, 1, 1), (3, 5, 508), (5, 519, 512), (1, 1033, 516)]
        moves = []
        for start, offset, size in spans:
            expected[offset : offset + size] = payload[start : start + size]
            moves.append((Endpoint(source + start, size, 0, 0, device), Endpoint(target + offset, size, 0, 36, device)))
        with SramBinding(worker) as batch:
            batch.callback(memory.free_local, (source, target))
            batch.input(source.tensor((len(payload),), DataType.UINT8), child=0, core=0, address=source, data=payload)
            exchange = indexer_exchange.prepare(batch, moves, device_ids=(device,), kernel=1, group=0)
        try:
            chip, args = producer_entry(st_platform, tmp_path, exchange)
            entry = worker.register(chip)
            run = batch.launch(entry, args)
            batch.wait(run, timeout=300)
            worker.unregister(entry)
            assert read(worker, target, len(expected)) == expected
        finally:
            batch.close()
