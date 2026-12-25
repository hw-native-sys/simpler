# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compose native public producers and the original ordered latest-row consumer."""

import json
import os
from pathlib import Path

import numpy as np
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from simpler_setup.runtime_builder import RuntimeBuilder
from simpler_setup.tools.wse.group_trace import generate_group_trace
from tests.st.wse.host_build_graph.dsv41.cases.common.measurement import collect
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.common.compressor_writeback import program

from . import application, verification


def _read(worker, address, nbytes):
    host = worker.create_buffer(nbytes)
    try:
        worker.copy_from(host, address)
        return bytes(host.host_view())
    finally:
        worker.release_buffer(host)


def compare(actual, expected, *, exact):
    assert exact
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def _read_binding(worker, name, binding):
    if name in ("selected_positions", "scan_scores"):
        dtype = "bf16" if name == "scan_scores" else "<i4"
        return {owner: read(worker, endpoint, dtype, (-1,)) for owner, endpoint in binding.items()}
    if isinstance(binding.get("endpoints"), tuple):
        return np.stack(
            [read(worker, endpoint, binding["dtype"], binding["shape"]) for endpoint in binding["endpoints"]]
        )
    values = [
        np.frombuffer(_read(worker, binding["addresses"][owner], binding["nbytes"]), "u1").reshape(binding["shape"])
        for owner in binding["owners"]
    ]
    return np.stack(values)


def run_case(
    case,
    work,
    *,
    platform="wsesim",
    chip_level=0,
    device_ids=(0, 1, 2, 3),
    scope_owners=None,
    k_postprocess="single_pe_sram",
):
    scope = tuple(range(120)) if scope_owners is None else tuple(scope_owners)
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
        built = program.build(platform, build_dir=work / "build", k_postprocess=k_postprocess)
        worker.init()
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.enable_dep_gen = True
        config.output_prefix = str(work / "capture")
        observations = []

        def run(inputs):
            with collect(work, edge=True) as events:
                bindings, plan, scan = application.deploy(
                    worker, inputs, built=built, config=config, device_ids=device_ids, scope_owners=scope
                )
            verification.check_run(work / "capture", plan, events)
            blocks = tuple(range(8)) if scan else application.CACHE_OWNERS
            observations.extend(verification.records(plan, scope, blocks, application.PROBE_BLOCK))
            for key in plan.keys:
                assert key.arguments.scalar(8) == inputs.get("publish_delay_iters", 0)
                assert key.members == scope[:8] and key.owner == scope[0]
                assert [(e.child, e.core) for e in key.outputs["input_k64"]] == [(0, r) for r in range(8)]
            if scan is not None:
                assert scan["delivery_members"] == 120
                observations.append(scan)
            result = {name: _read_binding(worker, name, binding) for name, binding in bindings.items()}
            plan.batch.close()
            return result

        application.example(case, run, compare)
        sync = {"status": "not requested"}
        if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1":
            trace = generate_group_trace(work / "capture")
            sync = trace["metadata"]
            assert sync["status"] == "complete" and sync["kernel_intervals"] > 0, sync
            kernels = [event["args"] for event in trace["traceEvents"] if event.get("cat") == "wse.kernel"]
            assert {event["device_id"] for event in kernels} == set(device_ids)
            (work / "sync.perfetto.json").write_text(json.dumps(trace))
        verdict = dict(case=case, status="PASS", records=observations, sync=sync)
        (work / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
        return verdict
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous
