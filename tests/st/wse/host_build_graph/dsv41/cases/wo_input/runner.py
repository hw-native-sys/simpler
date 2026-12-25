# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original numerical acceptance plus executed endpoint and reuse checks."""

import json
import os
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType
from simpler.wse import SramBinding

from simpler_setup.runtime_builder import RuntimeBuilder

from ...common.deployment import allocate_frames
from ...common.host_binding import encode_bf16
from ...common.workspace import allocate_workspaces
from ...operators.wo_input import program
from ..common.measurement import collect
from . import application, golden
from .audit import audit


def _read(worker, address, size):
    host = worker.create_buffer(size)
    try:
        worker.copy_from(host, address)
        return bytes(host.host_view())
    finally:
        worker.release_buffer(host)


def _outputs(worker, deployment):
    result = {}
    for name, views in program.output_bindings(worker, deployment).items():
        values = []
        for endpoint in views:
            raw = _read(worker, endpoint.address, endpoint.nbytes)
            values.append(np.frombuffer(raw, "u1").reshape(8, -1))
        result[name] = np.stack(values)
    return result


def run_case(case, work, *, platform="wsesim", chip_level=0, device_ids=(0, 1, 2, 3)):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(os.environ["DSV41_PROFILE"]).read_text())
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in device_ids]),
        platform=platform,
        runtime="host_build_graph",
        transport="mailbox",
    )
    try:
        compiled = program.build(platform, build_dir=work / "build", pto_isa_root=None)
        worker.init()

        def execute(deployment, executable, label):
            config = CallConfig()
            config.enable_chip_swimlane = chip_level
            config.output_prefix = str(work / label / "capture")
            arguments = program.arguments

            def checked(binding, *, group_id):
                calls = arguments(binding, group_id=group_id)
                report = audit(binding, calls)
                (work / label / "audit.json").write_text(json.dumps(report, indent=2))
                return calls

            with patch.object(program, "arguments", checked):
                run_handle, registrations = program.launch(worker, executable, deployment, config=config, group_id=0)
            run_handle.wait(timeout=600)
            for registration in reversed(registrations):
                worker.unregister(registration)
            return _outputs(worker, deployment)

        deployment = None
        for label in ("initial", "replay"):

            def run(inputs):
                nonlocal deployment
                if deployment is None:
                    deployment = program.prepare(worker, inputs, device_ids=device_ids)
                return execute(deployment, compiled, label)

            with collect(work / label) as events:
                application.example(case, run, np.testing.assert_array_equal)
            _check(events, {} if label == "replay" else {8192: 64, 2048: 64})

        changed = golden.make_inputs(case)
        changed["attention"].data *= -1
        reference = golden.reference(changed)
        placement = (tuple(range(0, 30, 2)) + tuple(range(1, 30, 2)),) * 4
        with collect(work / "changed") as events:
            deployment = program.prepare(worker, changed, device_ids=device_ids, placement=placement)
            result = execute(deployment, compiled, "changed")
        _check(events, {8192: 64, 2048: 64})
        for name in reference:
            np.testing.assert_array_equal(result[name], reference[name])

        resident = program.build(platform, build_dir=work / "resident-build", attention_count=16)
        with pytest.raises(RuntimeError, match="abort producer"):
            with SramBinding(worker) as producer:
                aborted = _resident(producer, changed)
                raise RuntimeError("abort producer")
        with SramBinding(worker) as consumer, pytest.raises(ValueError, match="live initialized producer"):
            program.prepare(worker, aborted, device_ids=device_ids, batch=consumer)
        consumer.close()
        with collect(work / "resident") as events:
            with SramBinding(worker) as batch:
                inputs = _resident(batch, changed)
                stale = dict(inputs["rotation"], host=-changed["rotation"].data)
                with pytest.raises(ValueError, match="stale rotation"):
                    program.prepare(worker, dict(inputs, rotation=stale), device_ids=device_ids, batch=batch)
                deployment = program.prepare(worker, inputs, device_ids=device_ids, placement=placement, batch=batch)
                allocate_workspaces(batch, deployment)
            result = execute(deployment, resident, "resident")
        _check(events, {32768: 16, 2048: 64})
        for name in reference:
            np.testing.assert_array_equal(result[name], reference[name])
        complete = program.build(platform, build_dir=work / "complete-build", attention_count=1)
        with collect(work / "complete") as events:
            with SramBinding(worker) as batch:
                address = worker.device_memory(worker_id=0).alloc_local((0,), shape=(526336,), dtype=DataType.UINT8)
                batch.callback(worker.device_memory(worker_id=0).free_local, address)
                first, table = address[0], address[0] + 524288
                attention = batch.view(first.tensor((16, 32, 512), DataType.BFLOAT16), child=0, core=0, address=first)
                rotation = batch.view(table.tensor((8, 32, 2), DataType.FLOAT32), child=0, core=0, address=table)
                batch.input(attention, data=encode_bf16(changed["attention"].data))
                batch.input(rotation, data=changed["rotation"].data.astype("<f4").tobytes())
                inputs = dict(attention=attention, rotation=rotation)
                deployment = program.prepare(worker, inputs, device_ids=device_ids, placement=placement, batch=batch)
                allocate_workspaces(batch, deployment)
                assert sum(mask.bit_count() for mask in deployment["remote"]) == 63
            result = execute(deployment, complete, "complete")
        _check(events, {524288: 1, 2048: 1})
        with collect(work / "complete-replay") as events:
            replay = execute(deployment, complete, "complete-replay")
        _check(events, {})
        for name in reference:
            np.testing.assert_array_equal(replay[name], reference[name])
        for name in reference:
            np.testing.assert_array_equal(result[name], reference[name])
        return dict(case=case, status="PASS", repetitions=6)
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous


def _check(events, expected):
    ops = Counter(event["op"] for event in events)
    assert ops["submit"] == ops["submit_next_level_group"] == ops["wait"] == 1 and not ops["submit_next_level"]
    uploads = [event for event in events if event["op"] == "h2d"]
    assert all(event["memory"] == "sram" for event in uploads)
    # One deployment marker per active Core at deployment. No Python table upload.
    expected = {**expected, 1: 64} if expected else {}
    assert Counter(event["nbytes"] for event in uploads) == expected


def _resident(batch, values):
    """Bind sixteen attention roots and one static rotation replica per Device."""
    memories = tuple(batch.worker.device_memory(worker_id=i) for i in range(4))
    windows, _ = allocate_frames(batch, memories, ((0, 3, 7, 11),) * 4, ((34816, 32768, 32768, 32768),) * 4)
    from ...common.rotation import RotationReplica  # noqa: PLC0415

    roots, replicas = [], []
    for child, row in enumerate(windows):
        for core, address in zip((0, 3, 7, 11), row, strict=True):
            view = batch.view(address.tensor((32, 512), DataType.BFLOAT16), child=child, core=core, address=address)
            batch.input(view, data=encode_bf16(values["attention"].data.reshape(16, 32, 512)[len(roots)]))
            roots.append(view)
        target = row[0] + 32768
        table = batch.view(target.tensor((8, 32, 2), DataType.FLOAT32), child=child, core=0, address=target)
        replicas.append(RotationReplica(batch, table, values["rotation"].data.astype("<f4").tobytes()))
    return dict(attention=roots, rotation=dict(endpoints=replicas, host=values["rotation"]))
