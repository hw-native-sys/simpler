# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Exercise the SRAM primitives on one Device and across four Devices."""

from pathlib import Path

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable

# Non-monotonic physical placement distinguishes group rank from core ID.
CORES = (29, 21, 26, 23, 24, 25, 22, 27, 28, 20)


@pytest.mark.manual(["wsesim"])
@pytest.mark.platforms(["wsesim"])
@pytest.mark.runtime("host_build_graph")
@pytest.mark.device_count(4, aligned=True)
@pytest.mark.parametrize("members", [10, 40], ids=["local-dma", "domain-dma"])
def test_sram_collectives(members, st_platform, st_device_ids):
    worker = Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, num_sub_workers=0
    )
    try:
        entry = build_callable(
            st_platform,
            Path(__file__).parent,
            "orchestration.cpp",
            [D.INOUT] * len(CORES) + [D.SCALAR] * (1 + len(st_device_ids) + len(CORES)),
            [("pto_collective.cpp", [D.INOUT])],
        )
        handle = worker.register(entry)
        worker.init()
        memories = [worker.device_memory(worker_id=i) for i in range(4)]
        arenas = [memory.get_base_addr(coreid=core) for core in CORES for memory in memories]
        inbox = 17408
        arena_bytes = inbox + 40 * 512
        data = np.random.default_rng(18).integers(-1000, 1000, (40, 1280)).astype("<f4")
        host = worker.create_buffer(arena_bytes)
        try:
            for rank, arena in enumerate(arenas):
                host.host_view()[:] = data[rank].tobytes() + bytes([0xA5]) * (arena_bytes - 5120)
                worker.copy_to(arena, host)
        finally:
            worker.release_buffer(host)
        arguments = []
        for child in range(4):
            args = TaskArgs()
            for arena in arenas[child::4]:
                args.add_tensor(arena.tensor(shapes=(arena_bytes,), dtype=DataType.UINT8), TensorArgType.INOUT)
            for value in (int(members == 40), *st_device_ids, *CORES):
                args.add_scalar(value)
            arguments.append(args)
        config = CallConfig()

        def launch(orch, _args, _config):
            orch.submit_next_level_group(handle, arguments, config, workers=list(range(4)))

        worker.submit(launch).wait(timeout=180)
        for rank, arena in enumerate(arenas):
            host = worker.create_buffer(arena_bytes)
            try:
                worker.copy_from(host, arena)
                raw = np.frombuffer(bytes(host.host_view()), dtype="u1")
            finally:
                worker.release_buffer(host)
            group = data[rank % 4 :: 4] if members == 10 else data
            owner = rank // 4 if members == 10 else rank
            values = np.stack([row[i : i + 2] for i, row in enumerate(group)])
            expected = np.full(inbox - 5120, 0xA5, dtype="u1")
            total = values.sum(axis=0).view("u1")
            expected[8 * owner : 8 * owner + 8] = total
            start = 1024 + 8 * owner
            expected[start : start + values.nbytes] = values.view("u1").ravel()
            if owner == 0:
                expected[2048 : 2048 + values.nbytes] = values.view("u1").ravel()
                reduced = np.stack([row[i : i + 254] for i, row in enumerate(group)]).sum(axis=0)
                expected[3072 : 3072 + reduced.nbytes] = reduced.view("u1")
            start = 4096 + 8 * owner
            expected[start : start + 8] = values[0].view("u1")
            second = 9728 - 5120 + 4 * owner
            expected[second : second + 8] = group[0, 4:6].view("u1")
            wide = np.stack([row[i : i + 258] for i, row in enumerate(group)]).sum(axis=0)
            start = 5120 + 16 * owner
            expected[start : start + wide.nbytes] = wide.view("u1")
            # Select the destination's two floats from each sender's rank-local source.
            column = np.stack([row[i + 2 * owner : i + 2 * owner + 2] for i, row in enumerate(group)])
            base = 12288 - 5120 + 4 * owner
            expected[base : base + 8] = column[0].view("u1")
            expected[base + 1024 : base + 1032] = column.sum(axis=0).view("u1")
            expected[base + 2048 : base + 2048 + column.nbytes] = column.view("u1").ravel()
            for i, row in enumerate(group):
                slot = base + 3072 + 16 * (members - 1 - i)
                count = i % 4
                expected[slot : slot + 4 * count] = row[2 * i : 2 * i + count].view("u1")
                count = (i + 2 * owner) % 4 if i and owner != members - 1 else 0
                first = i + 4 * owner
                target = base + 4096 + 16 * ((members - 1 - i + owner) % members)
                expected[target : target + 4 * count] = row[first : first + count].view("u1")
            np.testing.assert_array_equal(raw[:5120], data[rank].view("u1"))
            np.testing.assert_array_equal(raw[5120:inbox], expected)
    finally:
        worker.close()
