# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A shared physical Group synchronizes PEs belonging to multiple native tasks."""

import json
import uuid
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from simpler_setup.tools.wse.group_trace import generate_group_trace
from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(4)]
POISON = 0xA5A5A5A5


def expected_result(mode):
    result = np.full((2, 8, 64), POISON, dtype=np.uint32)
    stages = 2 if mode in (1, 3, 6) else 1
    for stage in range(stages):
        members = [(2, 0), (4, 0), (6, 0), (8, 0)] if not stage or mode == 3 else [(10, 1), (12, 1)]
        if mode == 6:
            members = [(2, 2 * stage), (2, 2 * stage + 1)]
        size = len(members)
        for group in range(8 if mode == 2 else 1):
            row = result[stage, group]
            for rank, (core, pe) in enumerate(members):
                row[rank] = group * 1000 + stage * 100 + 30 + rank
                row[32 + 4 * rank : 36 + 4 * rank] = [rank, core, pe, size]
                for round_id in range(1, 4):
                    row[8 + 4 * (round_id - 1) + rank] = (
                        size * (group * 1000 + stage * 100 + 10 * round_id) + size * (size - 1) // 2
                    )
    return result


@pytest.mark.parametrize(
    "mode",
    range(8),
    ids=[
        "shared",
        "new-members",
        "eight-ids",
        "reuse-definition",
        "invalid-later-member",
        "out-of-range-id",
        "same-core-serial",
        "waits-for-member",
    ],
)
def test_shared_group_tasks(tmp_path, st_platform, st_device_ids, monkeypatch, mode):
    invalid = mode in (4, 5, 7)
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
    monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    built = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "shared_tasks_orch.cpp",
        [D.INOUT, D.SCALAR],
        [("shared_tasks.cpp", [D.INOUT, D.SCALAR, D.SCALAR])],
    )
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        worker.init()
        handle = worker.register(built)

        def launch(orch, _args, _config):
            orch.submit_next_level_group(handle, arguments, config, workers=list(range(4)))

        launch_entry = worker.register(launch, kind="orch")
        for repeat in range(1 if invalid else 2):
            addresses, arguments = [], []
            for child in range(4):
                address = worker.device_memory(worker_id=child).get_base_addr(memory="global") + 65536 + child * 8192
                buffer = worker.create_buffer(4096)
                try:
                    buffer.shm.buf[: buffer.nbytes] = np.full((2, 8, 64), POISON, dtype=np.uint32).tobytes()
                    worker.copy_to(address, buffer)
                finally:
                    worker.release_buffer(buffer)
                args = TaskArgs()
                args.add_tensor(address.tensor(shapes=(2, 8, 64), dtype=DataType.UINT32), TensorArgType.INOUT)
                args.add_scalar(mode)
                addresses.append(address)
                arguments.append(args)
            config = CallConfig()
            output = tmp_path / f"run-{repeat}"
            config.output_prefix = str(output)
            config.enable_chip_swimlane = 2
            if invalid:
                with pytest.raises(RuntimeError):
                    worker.submit(launch_entry).wait(timeout=90)
            else:
                worker.submit(launch_entry).wait(timeout=90)
            for address in addresses:
                buffer = worker.create_buffer(4096)
                try:
                    worker.copy_from(buffer, address)
                    actual = np.frombuffer(buffer.shm.buf[: buffer.nbytes], dtype=np.uint32).copy().reshape(2, 8, 64)
                finally:
                    worker.release_buffer(buffer)
                expected = np.full(actual.shape, POISON, dtype=np.uint32) if invalid else expected_result(mode)
                np.testing.assert_array_equal(actual, expected)
            records = [
                json.loads(line) for p in output.rglob("wse_barriers.*.jsonl") for line in p.read_text().splitlines()
            ]
            if invalid:
                assert not any(row.get("kind") == "kernel" and row.get("phase") == "begin" for row in records)
                continue
            if mode == 6:
                for path in output.rglob("wse_events.jsonl"):
                    events = [json.loads(line) for line in path.read_text().splitlines()][1:]
                    completed = next(row["seq"] for row in events if row["kind"] == 6 and row["task"] == 0)
                    starts = [row["seq"] for row in events if row["kind"] == 16 and row["task"] == 1]
                    assert starts and completed < min(starts)
            trace = generate_group_trace(output)
            assert trace["metadata"]["status"] == "complete", trace["metadata"]
            groups = [row for row in records if row.get("kind") == "group"]
            for device in st_device_ids:
                shared = [r for r in groups if r["device_id"] == device and r["epoch"] == 1 and r["phase"] == "arrive"]
                assert {r["task_id"] for r in shared} >= {0, 1}
            (output / "groups.perfetto.json").write_text(json.dumps(trace))
        worker.unregister(handle)
    finally:
        worker.close()
