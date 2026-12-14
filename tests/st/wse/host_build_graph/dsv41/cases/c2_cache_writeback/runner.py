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
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.runtime_builder import RuntimeBuilder
from simpler_setup.tools.wse.group_trace import generate_group_trace
from tests.st.wse.host_build_graph.dsv41.common.exchange import native as exchange
from tests.st.wse.host_build_graph.dsv41.operators.c2_compressor import program as compressor
from tests.st.wse.host_build_graph.dsv41.operators.c2_index_qw import program as indexer

from . import application


def _read(worker, address, nbytes):
    host = worker.create_buffer(nbytes)
    try:
        worker.copy_from(host, address)
        return bytes(host.shm.buf)
    finally:
        worker.release_buffer(host)


def compare(actual, expected, *, exact):
    assert exact
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def _read_binding(worker, binding):
    values = [
        np.frombuffer(_read(worker, binding["addresses"][owner], binding["nbytes"]), "u1").reshape(binding["shape"])
        for owner in binding["owners"]
    ]
    return np.stack(values)


def run_case(case, work, *, platform="wsesim", capture=False, device_ids=(0, 1, 2, 3)):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(os.environ["DSV41_PROFILE"]).read_text())
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
    pin = None
    worker = Worker(
        level=3,
        platform=platform,
        runtime="host_build_graph",
        transport="local",
        device_ids=device_ids,
        num_sub_workers=0,
    )
    try:
        comp = compressor.build(platform, build_dir=work / "build-compressor", pto_isa_root=pin)
        comp_entry = comp.register(worker)
        idx_entry = indexer.register(worker, platform, build_dir=str(work / "build-index"), pto_isa_root=pin)
        gather = exchange.build(platform, build_dir=str(work / "build-gather"), pto_isa_root=pin)
        worker.init()
        config = CallConfig()
        config.enable_chip_swimlane = 2 if capture else 0
        config.output_prefix = str(work / "capture")
        observations = []

        def run(inputs):
            bindings, runs = indexer.run_cache_writeback(
                worker,
                inputs,
                comp_entry=comp_entry,
                idx_entry=idx_entry,
                gather=gather,
                work=work,
                pin=pin,
                config=config,
                device_ids=device_ids,
            )
            for run in runs:
                deployment = run["index"]
                transfer = deployment["resident_transfer_plan"]
                if transfer is not None:
                    transfer.verify(worker)
                writeback = [plan.verify(worker) for plan in deployment["write_plans"]]
                assert sum(plan["publication_payload_bytes"] for plan in writeback) == 4 * 68, writeback
                assert sum(plan["target_payload_bytes"] for plan in writeback) == 4 * 8 * 136, writeback
                observations.append(
                    dict(
                        batch=run["batch"],
                        writeback=writeback,
                        latest=run["latest"].verify(worker),
                        phases=deployment["launch_metadata"],
                    )
                )
            return {name: _read_binding(worker, binding) for name, binding in bindings.items()}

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
