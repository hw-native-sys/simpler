# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run the original paged writer chain and compare every declared byte."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.host_build_graph.dsv41.cases.c2_cache_writeback.verification import check_run, records
from tests.st.wse.host_build_graph.dsv41.cases.common.measurement import collect
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.common.compressor_writeback.kernels.orchestration import deploy
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload

from . import application


def compare(actual, expected, *, exact=False):
    assert exact
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    np.testing.assert_array_equal(actual, expected)


def _check_static(worker, plan):
    """The completed plan must protect the actual fields it will reuse on replay."""
    compressor = plan.compressor
    stable = ("header", "wk", "gamma", "rotation", "table0", "peers0", "x0")
    if compressor.batches == 2:
        stable += ("peers1", "x1")
    with patch.object(worker, "copy_to", side_effect=AssertionError("stale C1 upload reached the device")):
        for name in stable:
            endpoint = compressor.fields[compressor.roots[0], name]
            for offset in (0, endpoint.nbytes - 1):
                with pytest.raises(ValueError, match="overlaps retained"):
                    upload(worker, endpoint.address + offset, b"\x00")
    plan.validate()


def _collect(worker, binding):
    if "endpoint" in binding:
        return read(worker, binding["endpoint"], "u1", binding["shape"])
    if isinstance(binding.get("endpoints"), (list, tuple)):
        return np.stack(
            [
                read(worker, endpoint, binding.get("dtype", "u1"), binding["shape"][1:])
                for endpoint in binding["endpoints"]
            ]
        )
    if binding["memory"] == "global":
        host = worker.create_buffer(binding["nbytes"])
        try:
            worker.copy_from(host, binding["addresses"][binding["owners"][0]])
            raw = bytes(host.host_view())
        finally:
            worker.release_buffer(host)
        return np.frombuffer(raw, "u1").copy().reshape((1, *binding["shape"]))
    return np.stack([read(worker, binding["endpoints"][owner], "u1", binding["shape"]) for owner in binding["owners"]])


def run_case(case, work, *, profile=None, pto_isa_root=None, chip_level=0, device_ids=(0, 1, 2, 3)):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(profile or os.environ["DSV41_PROFILE"]).read_text())
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
    try:
        with Worker(
            WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in device_ids]),
            platform="wsesim",
            runtime="host_build_graph",
        ) as worker:
            worker.init()
            for child in range(4):
                memory = worker.device_memory(worker_id=child)
                memory.get_base_addr(coreid=29)
                try:
                    memory.get_base_addr(coreid=30)
                except (ValueError, RuntimeError, IndexError):
                    pass
                else:
                    raise AssertionError("c1_cache_writeback requires the explicit 30-Core profile")
            evidence = []

            def run(inputs):
                invoked = []
                check = deploy.check_disjoint

                def overlap(memories, devices, normalized, destinations):
                    check(memories, devices, normalized, destinations)
                    if not invoked:
                        assert not any(e["op"] == "h2d" for e in events)
                        with pytest.raises(ValueError, match="live SRAM"):
                            check(memories, devices, normalized, (normalized[0], *destinations[1:]))
                        invoked.append(True)

                with collect(work, edge=True) as events, pytest.MonkeyPatch.context() as guard:
                    guard.setattr(deploy, "check_disjoint", overlap)
                    outputs, plan = application.deploy_cache_chain(
                        worker,
                        inputs,
                        work=work,
                        pto_isa_root=pto_isa_root,
                        chip_level=chip_level,
                        device_ids=device_ids,
                    )
                assert invoked
                check_run(work / "capture", plan, events)
                scope = tuple(30 * (r % 4) + r // 4 for r in range(120))
                evidence.extend(records(plan, scope, application.CACHE_OWNERS, application.PROBE_OWNER))
                for key in plan.keys:
                    assert key.owner == 3 and key.members == application.golden.K_MEMBERS
                if plan.compressor is not None:
                    _check_static(worker, plan)
                actual = {name: _collect(worker, binding) for name, binding in outputs.items()}
                plan.batch.close()
                return actual

            application.example(case, run, compare)
            (work / "handoff-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
            return dict(case=case, status="PASS", batches=len(evidence), evidence=evidence)
    finally:
        RuntimeBuilder._LIB_DIR = previous
