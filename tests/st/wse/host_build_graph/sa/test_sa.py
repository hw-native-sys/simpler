# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise scalar publication across tasks through the WSE PE executor."""

import json
import os
import socket
import uuid
from pathlib import Path

import pytest
import torch
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, TaskArgs

from examples.wse.host_build_graph.sa_collectives.run import run
from simpler_setup.tools.wse.barrier_records import read_records
from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


@pytest.mark.parametrize("default_dtype", [torch.float32, torch.float64], ids=["fp32-default", "fp64-default"])
def test_sa_collectives(tmp_path, st_platform, st_device_ids, default_dtype, monkeypatch):
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(default_dtype)
        run(st_platform, st_device_ids[0], tmp_path)
    finally:
        torch.set_default_dtype(previous)

    # All four examples synchronize after init. AllGather also protects both rounds of reads.
    for case, rounds in (("two_producers", 1), ("all_gather", 3), ("reduce_sum", 1), ("all_to_all", 1)):
        records, _, issues = read_records(tmp_path / case)
        assert not issues
        group = [row for row in records if row["kind"] == "group"]
        assert len(group) == 2 * 4 * rounds
        for epoch in range(1, rounds + 1):
            members = [row for row in group if row["epoch"] == epoch]
            arrivals = [row for row in members if row["phase"] == "arrive"]
            releases = [row for row in members if row["phase"] == "release"]
            for phase in (arrivals, releases):
                assert sorted(row["core_id"] for row in phase) == [0, 1, 2, 3]
            assert max(row["monotonic_ns"] for row in arrivals) <= min(row["monotonic_ns"] for row in releases)


@pytest.fixture
def notices():
    reader, writer = socket.socketpair()
    with reader, writer:
        yield reader, writer.fileno()


@pytest.mark.parametrize(
    "mode, error",
    [
        pytest.param(0, None, id="core-events"),
        pytest.param(1, "unconsumed event", id="unconsumed"),
        pytest.param(2, "SA producer failed", id="cancel-waiters"),
        pytest.param(3, None, id="unsynchronized"),
        pytest.param(4, None, id="peer-exit"),
        pytest.param(5, "unconsumed event", id="unsynchronized-unconsumed"),
        pytest.param(6, None, id="same-core-blocks"),
        pytest.param(7, "unconsumed event", id="deferred-unconsumed"),
    ],
)
def test_sa_protocol(tmp_path, st_platform, st_device_ids, capfd, mode, error, notices):
    reader, writer = notices
    signature = [D.SCALAR, D.SCALAR]
    program = build_callable(
        st_platform, Path(__file__).parent / "kernels", "orchestration.cpp", signature, [("protocol.cpp", signature)]
    )
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(program)
        args = TaskArgs()
        args.add_scalar(mode)
        args.add_scalar(writer)
        config = CallConfig()
        # Without capture, distributed leaves defer their completion accounting.
        if mode != 7:
            config.output_prefix = str(tmp_path)
        if error is None:
            worker.run(handle, args, config)
            if mode == 3:
                reader.settimeout(5)
                assert reader.recv(1) == b"W"
                calendar = json.loads((tmp_path / "calendar.json").read_text())
                rows = [row for core in calendar["cores"] for row in core]
                assert len(rows) == 2 and all(not row["sync_start"] for row in rows)
                assert calendar["waits"] == [[], [0]]
                worker.run(handle, args, config)
                assert reader.recv(1) == b"W"
        else:
            submission = worker.submit(handle, args, config)
            try:
                if mode == 2:
                    reader.settimeout(60)
                    assert reader.recv(1) == b"B"
                    # A lost wakeup would leave the waiter asleep until its 15-second deadline.
                    reader.settimeout(5)
                    assert reader.recv(1) == b"C"
            finally:
                with pytest.raises(RuntimeError):
                    submission.wait(timeout=60)
            assert error in capfd.readouterr().err
