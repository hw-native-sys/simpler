# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A physical GM-domain Group shares barriers across independent Device ID spaces."""

import contextlib
import json
import os
import shutil
import sys
import tempfile
from array import array
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from simpler_setup.runtime_builder import RuntimeBuilder
from simpler_setup.tools.wse.calendar_recording import read_recording
from simpler_setup.tools.wse.capture_export import export_capture
from simpler_setup.tools.wse.runner import run_capture
from simpler_setup.tools.wse.swimlane import generate_wse_trace
from tests.st.wse.build_profile import L25_CONFIG, build_profile
from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(8, aligned=True),
    pytest.mark.usefixtures("shared_domain_profile"),
]


def run_domain_groups(output, physical, mode=0, monkeypatch=None, chip_level=2):
    directories = []
    original = tempfile.TemporaryDirectory

    def track(*args, **kwargs):
        value = original(*args, **kwargs)
        if kwargs.get("prefix") == "simpler-device-group-":
            directories.append(Path(value.name))
        return value

    if monkeypatch:
        monkeypatch.setattr(tempfile, "TemporaryDirectory", track)
    first, right, other = physical[0], physical[3], physical[4]
    devices = [other, right, first]
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform="wsesim",
        runtime="host_build_graph",
    )
    entry = worker.register(
        build_callable(
            "wsesim",
            Path(__file__).parent / "kernels",
            "domain_orchestration.cpp",
            [D.INOUT, D.INOUT, D.SCALAR, D.SCALAR, D.SCALAR, D.SCALAR],
            [("domain.cpp", [D.INOUT, D.INOUT, D.SCALAR])],
        )
    )
    spec = json.loads(L25_CONFIG.read_text())
    width = spec["hardware"]["devices_per_gm_domain"]
    domains = sorted({device // width for device in devices})
    try:
        worker.init()
        bindings, markers, expected = [], [], []
        for child, device in enumerate(devices):
            gm = worker.device_memory(worker_id=child).get_base_addr(memory="global")
            payload, marker = gm + 4096, gm + 8192 + 64 * child
            buffer = worker.create_buffer(24)
            try:
                buffer.shm.buf[: buffer.nbytes] = array("I", [0xA5000000 + child] * 6).tobytes()
                worker.copy_to(marker, buffer)
            finally:
                worker.release_buffer(buffer)
            markers.append(marker)
            expected.append((device, child, gm.nbytes))
            args = TaskArgs()
            args.add_tensor(payload.tensor(shapes=(4,), dtype=DataType.UINT32), TensorArgType.INOUT)
            args.add_tensor(marker.tensor(shapes=(6,), dtype=DataType.UINT32), TensorArgType.INOUT)
            args.add_scalar(first)
            args.add_scalar(right)
            args.add_scalar(other)
            args.add_scalar(mode)
            bindings.append(args)
        config = CallConfig()
        config.enable_chip_swimlane = chip_level

        def launch(orch, _args, _config):
            orch.submit_next_level_group(entry, bindings, config, workers=list(range(3)))

        launch_entry = worker.register(launch, kind="orch")
        for iteration in range(1 if mode else 2):
            config.output_prefix = str(output / str(iteration))
            if mode:
                with pytest.raises(RuntimeError):
                    worker.submit(launch_entry).wait(timeout=90)
                root = directories[0]
                page = os.sysconf("SC_PAGE_SIZE")
                with (root / "gm").open("rb") as backing:
                    for device, child, size in expected:
                        stride = (size + page - 1) // page * page
                        backing.seek(domains.index(device // width) * stride + 8192 + 64 * child)
                        assert array("I", backing.read(24)).tolist() == [0xA5000000 + child] * 6
                records = list(output.rglob("chip_swimlane_records.json"))
                for record in records:
                    # No rejected submission may enter a PE kernel.
                    trace = generate_wse_trace(read_recording(record), 2)
                    assert not any(e.get("cat") == "wse.kernel" for e in trace["traceEvents"])
            else:
                worker.submit(launch_entry).wait(timeout=90)
                for marker, (device, child, _size) in zip(markers, expected, strict=True):
                    buffer = worker.create_buffer(24)
                    try:
                        worker.copy_from(buffer, marker)
                        actual = array("I", bytes(buffer.shm.buf[: buffer.nbytes])).tolist()
                    finally:
                        worker.release_buffer(buffer)
                    assert actual[:2] == [42, 42]
                    assert actual[2:] == ([406, 806] * 2 if device != other else [0xA5000000 + child] * 4)
                if directories:
                    assert not list(directories[0].rglob("invocation-*"))
    finally:
        with contextlib.suppress(RuntimeError):
            worker.close()


def test_domain_group_reuses_binding_with_ordinary_peer(tmp_path, st_device_ids, monkeypatch):
    run_domain_groups(tmp_path, sorted(st_device_ids), monkeypatch=monkeypatch)


@pytest.mark.parametrize(
    "mode", [1, 2, 3, 4, 5], ids=["missing-device", "duplicate", "cross-domain", "wrong-pe", "ordered-list"]
)
def test_invalid_domain_group_starts_no_kernel_and_preserves_gm(tmp_path, st_device_ids, monkeypatch, mode):
    run_domain_groups(tmp_path, sorted(st_device_ids), mode, monkeypatch)


@pytest.mark.parametrize("fault", [None, "missing-release", "foreign-kernel"])
@pytest.mark.manual(["wsesim"])
def test_domain_group_sync_only_evidence(tmp_path, st_device_ids, fault):
    if not os.environ.get("DYNAMORIO_ROOT") and not shutil.which("drrun"):
        pytest.skip("DynamoRIO SDK required for sync-only capture")
    program = (
        "import json, sys; from pathlib import Path; "
        "from simpler_setup.runtime_builder import RuntimeBuilder; "
        "RuntimeBuilder._LIB_DIR = Path(sys.argv[3]); "
        "from tests.st.wse.host_build_graph.groups.test_domain_groups import run_domain_groups; "
        "run_domain_groups(Path(sys.argv[1]), json.loads(sys.argv[2]), chip_level=0)"
    )
    run_capture(
        tmp_path,
        [sys.executable, "-c", program, str(tmp_path), json.dumps(sorted(st_device_ids)), str(RuntimeBuilder._LIB_DIR)],
        memory=False,
        sync=True,
        chip_level=0,
    )
    report = tmp_path / "merged_swimlane.json"
    trace = json.loads(report.read_bytes())
    evidence = trace["metadata"]["domain_barrier_evidence"]
    assert evidence["status"] == "complete"
    assert evidence["barrier_rounds"] == 8 and evidence["member_waits"] == 32
    assert trace["metadata"]["dfx"] == {"memory": False, "sync": True, "chip_swimlane_level": 0}
    assert all(e["status"] == "complete" for e in trace["metadata"]["barrier_evidence"])
    kernels = {(e["pid"], e["tid"]) for e in trace["traceEvents"] if e.get("cat") == "wse.kernel"}
    waits = [e for e in trace["traceEvents"] if e.get("cat") == "wse.sync.barrier"]
    assert {(e["pid"], e["tid"]) for e in waits} <= kernels
    groups = [e for e in waits if e["args"]["kind"] == "group"]
    assert {e["args"]["device_id"] for e in groups} == {st_device_ids[0], st_device_ids[3]}
    assert any(e["args"]["last_arrival"] for e in groups)
    if not fault:
        return
    stream = next(
        p
        for p in tmp_path.rglob("wse_barriers.*.jsonl")
        if json.loads(p.read_text().splitlines()[0])["device_id"] == st_device_ids[3]
    )
    original = stream.read_bytes()
    records = [json.loads(line) for line in original.splitlines()]
    if fault == "missing-release":
        index = next(i for i, r in enumerate(records) if r.get("kind") == "group" and r.get("phase") == "release")
        del records[index]
        for sequence, row in enumerate(records[1:-1]):
            row["seq"] = sequence
        records[-1]["events"] -= 1
    else:
        for row in records:
            if row.get("kind") == "kernel":
                row["run_id"] += 100
    try:
        stream.write_text("\n".join(json.dumps(row) for row in records) + "\n")
        export_capture(tmp_path, memory=False, sync=True, chip_level=0)
        status = json.loads(report.read_bytes())["metadata"]["domain_barrier_evidence"]["status"]
        assert status == ("incomplete" if fault == "missing-release" else "mismatched")
    finally:
        stream.write_bytes(original)
        export_capture(tmp_path, memory=False, sync=True, chip_level=0)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    RuntimeBuilder._LIB_DIR = Path(build_profile(L25_CONFIG, args.output / "runtime")["lib_dir"])
    run_domain_groups(args.output, list(range(8)))
