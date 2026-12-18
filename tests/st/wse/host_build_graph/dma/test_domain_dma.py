# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Four-Device DMA routes, physical ownership, strided guards and repeated reuse."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L25_CONFIG, build_profile
from tests.st.wse.host_build_graph.scene_helpers import build_callable
from tests.st.wse.host_build_graph.shared_sram.program import upload
from tests.st.wse.host_build_graph.shared_sram.test_shared_sram import _download

from . import program

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
    pytest.mark.manual(["wsesim"]),
]


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (2, 0, 3, 1)])
def test_two_round_domain_dma_all_to_all(tmp_path, st_platform, st_device_ids, monkeypatch, order):
    devices = [st_device_ids[index] for index in order]
    profile = build_profile(L25_CONFIG, tmp_path / "runtime")
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(profile["lib_dir"]))
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    entry = program.register(worker, st_platform)
    try:
        worker.init()
        inputs = np.arange(1024, dtype=np.float32).reshape(8, 128)
        binding = program.prepare(worker, inputs)
        for run in range(2):
            config = CallConfig()
            config.enable_chip_swimlane = 2
            config.output_prefix = str(tmp_path / "capture" / str(run))
            program.submit(worker, entry, binding, run, config).wait(timeout=120)
            for child in range(4):
                for target_index, target_core in enumerate((0, 29)):
                    half = 1 - target_index
                    source_core = (0, 29)[half]
                    actual = _download(worker, binding.outputs[child][target_index], (2, 4, 4, 160))
                    expected = np.full_like(actual, -999)
                    records = _download(worker, binding.observations[child][target_index], (2, 4, 8), np.uint64)
                    for round_id in range(2):
                        for source, device in enumerate(devices):
                            marker = run * 2000000 + round_id * 1000000 + device * 10000 + source_core * 1000
                            for pe in range(4):
                                values = inputs[half * 4 + pe] + marker + np.float32(0.5)
                                for row in range(4):
                                    expected[round_id, source, pe, row * 40 : row * 40 + 32] = values[
                                        row * 32 : row * 32 + 32
                                    ]
                        assert (
                            records[round_id, :, 0:4].tolist()
                            == [[address.base for address in binding.sources[half]]] * 4
                        )
                        assert records[round_id, :, 5].tolist() == [target_core] * 4
                        assert records[round_id, :, 6].tolist() == list(range(4))
                        assert records[round_id, :, 7].tolist() == [(2 * run + round_id) * 4 + 4] * 4
                    np.testing.assert_array_equal(actual, expected)
                    guarded = worker.device_memory(worker_id=child).get_base_addr(coreid=target_core) + 8128
                    guard = _download(worker, guarded, (544,))
                    np.testing.assert_array_equal(guard[:16], np.full(16, -999, dtype=np.float32))
                    np.testing.assert_array_equal(guard[-16:], np.full(16, -999, dtype=np.float32))
        np.testing.assert_array_equal(_download(worker, binding.counters, (2,), np.uint64), [16, 16])
    finally:
        worker.close()
    calendars = [json.loads(path.read_text()) for path in (tmp_path / "capture").rglob("calendar.json")]
    assert len(calendars) == 8
    for calendar in calendars:
        assert calendar["waits"] == [[], [], [0, 1], [2], [2], [3, 4], [5], [5], [6, 7], [8], [8], [9, 10]]
        assert {core for core, tasks in enumerate(calendar["cores"]) if tasks} == {0, 29}
    requests = []
    for path in (tmp_path / "capture").rglob("chip_swimlane_records.json"):
        raw = json.loads(path.read_text())
        layout = json.loads(path.with_name("wse_sram.json").read_text())
        assert layout["device_id"] in devices and len(layout["cores"]) == 30
        phases = {}
        for row in sorted(raw["dma_records"], key=lambda row: row["monotonic_ns"]):
            phases.setdefault((row["core_id"], row["request_id"]), []).append(row["phase"])
        assert all(values == ["submit", "begin", "complete"] for values in phases.values())
        for row in raw["dma_records"]:
            if row["phase"] == "submit":
                assert row["core_id"] in (0, 29) and row["src_core"] == 29 - row["core_id"]
                assert row["src_device_id"] in devices and row["pe_id"] in range(4)
                assert (row["rows"], row["row_bytes"], row["src_stride_bytes"], row["dst_stride_bytes"]) == (
                    4,
                    128,
                    128,
                    160,
                )
                assert row["src_offset"] == 8192 + row["pe_id"] * 512
                assert row["notify_offset"] == (row["core_id"] * 4 + row["pe_id"]) * 4
                requests.append({**row, "dst_device_id": layout["device_id"]})
    assert len(requests) == 512
    assert {row["src_device_id"] for row in requests} == set(devices)
    pairs = Counter(
        (row["src_device_id"], row["dst_device_id"], row["src_core"], row["core_id"], row["pe_id"]) for row in requests
    )
    assert pairs == Counter(
        {
            (source, target, core, 29 - core, pe): 4
            for source in devices
            for target in devices
            for core in (0, 29)
            for pe in range(4)
        }
    )
    (tmp_path / "acceptance.json").write_text(
        json.dumps(
            {
                "devices": devices,
                "requests": len(requests),
                "payload_bytes": len(requests) * 512,
                "domain_paths": 16,
                "producer_cores": [0, 29],
                "runs": 2,
                "rounds_per_root": 2,
                "root_submissions": 2,
                "calendars": len(calendars),
                "status": "PASS",
            },
            indent=2,
        )
        + "\n"
    )


def test_domain_dma_push(tmp_path, st_platform, st_device_ids, monkeypatch):
    devices = [st_device_ids[i] for i in (2, 0, 3, 1)]
    profile = build_profile(L25_CONFIG, tmp_path / "runtime")
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(profile["lib_dir"]))
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    signature = [D.IN, D.INOUT, D.INOUT]
    entry = worker.register(
        build_callable(
            st_platform,
            Path(__file__).parent / "kernels",
            "push_orchestration.cpp",
            signature,
            [("push.cpp", signature)],
        )
    )
    try:
        worker.init()
        memories = [worker.device_memory(worker_id=i) for i in range(4)]
        arguments, targets = [], []
        for i, memory in enumerate(memories):
            src = memory.get_base_addr(coreid=0) + 8192
            local_peer = memory.get_base_addr(coreid=29) + 16384
            remote = memories[(i + 1) % 4].get_base_addr(coreid=0) + 32768
            values = np.arange(128, dtype=np.float32) + i * 1000
            upload(worker, src, values)
            args = TaskArgs()
            args.add_tensor(src.tensor(shapes=(128,), dtype=DataType.FLOAT32), TensorArgType.INPUT)
            for address in (local_peer, remote):
                upload(worker, address, np.full(160, -1, dtype=np.float32))
                args.add_tensor(address.tensor(shapes=(160,), dtype=DataType.FLOAT32), TensorArgType.INOUT)
            arguments.append(args)
            targets.append((local_peer, remote, values))

        def root(orch, _args, config):
            call = CallConfig()
            call.enable_chip_swimlane = 2
            call.output_prefix = str(tmp_path / "push")
            orch.submit_next_level_group(entry, arguments, call, workers=list(range(4)))

        worker.submit(root).wait(timeout=120)
        for local_peer, remote, values in targets:
            expected = np.full(160, -1, dtype=np.float32)
            expected[:128] = values
            np.testing.assert_array_equal(_download(worker, local_peer, (160,)), expected)
            expected.fill(-1)
            expected.reshape(4, 40)[:, :32] = values.reshape(4, 32)
            np.testing.assert_array_equal(_download(worker, remote, (160,)), expected)
    finally:
        worker.close()
    captures = list((tmp_path / "push").rglob("chip_swimlane_records.json"))
    assert len(captures) == 4
    for path in captures:
        device = json.loads(path.with_name("wse_sram.json").read_text())["device_id"]
        submits = [r for r in json.loads(path.read_text())["dma_records"] if r["phase"] == "submit"]
        assert all(r["core_id"] == r["src_core"] == 0 and r["src_device_id"] == device for r in submits)
        assert {(r["dst_device_id"], r["dst_core"], r["dst_offset"]) for r in submits} == {
            (device, 29, 16384),
            (devices[(devices.index(device) + 1) % 4], 0, 32768),
        }
