# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Byte boundaries of four-PE region gathers."""

from types import SimpleNamespace

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.common import indexer_exchange, indexer_runtime
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.k import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.device_count(1),
    pytest.mark.runtime("host_build_graph"),
]


def test_unaligned_segment_tails(tmp_path, st_device_ids, st_platform):
    (device,) = st_device_ids
    payload = bytes(range(256)) * 3
    expected = bytearray([0xA5] * 1600)
    with Worker(WorkerSpec(2, device_id=device), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        memory = worker.device_memory()
        source, target = memory.alloc_local((0, 36), shape=(1600,), dtype=DataType.UINT8)
        upload(worker, source, payload)
        upload(worker, target, bytes(expected))
        spans = [(7, 1, 1), (3, 5, 508), (5, 519, 512), (1, 1033, 516)]
        moves = []
        for start, offset, size in spans:
            expected[offset : offset + size] = payload[start : start + size]
            moves.append((Endpoint(source + start, size, 0, 0, device), Endpoint(target + offset, size, 0, 36, device)))
        with SramBinding(worker) as batch:
            batch.callback(memory.free_local, (source, target))
            exchange = indexer_exchange.prepare(batch, moves, device_ids=(device,), kernel=1, group=0)
            stages = {name: indexer_runtime.empty() for name in ("deliver", "key", "publish")}
            stages["producer"] = exchange.arguments
            root = indexer_runtime.Root(
                batch, (device,), stages, {"producer": 1}, images=(), children=(0,), core_ids=(0, 36)
            )
            binding = SimpleNamespace(root=root, validate=root.validate)
        try:
            entry = program.build(build_dir=tmp_path / "exchange").register(binding)
            run = entry.launch(binding)
            entry.wait(run, timeout=300)
            entry.retire(run)
            assert (
                read(worker, Endpoint(target, len(expected), 0, 36, device), "u1", (len(expected),)).tobytes()
                == expected
            )
        finally:
            batch.close()
