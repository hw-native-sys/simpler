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

import numpy as np
from simpler import Worker

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read

from . import application


def compare(actual, expected, *, exact=False):
    assert exact
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    np.testing.assert_array_equal(actual, expected)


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
            raw = bytes(host.shm.buf)
        finally:
            worker.release_buffer(host)
        return np.frombuffer(raw, "u1").copy().reshape((1, *binding["shape"]))
    return np.stack([read(worker, binding["endpoints"][owner], "u1", binding["shape"]) for owner in binding["owners"]])


def run_case(case, work, *, profile=None, pto_isa_root=None, capture=False, device_ids=(0, 1, 2, 3)):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(profile or os.environ["DSV41_PROFILE"]).read_text())
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
    programs = application.build_spec(build_dir=work / "build", pto_isa_root=pto_isa_root)
    try:
        with Worker(
            level=3, platform="wsesim", runtime="host_build_graph", device_ids=device_ids, num_sub_workers=0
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
                actual = {}
                for bindings, record in application.deploy_cache_chain(
                    worker,
                    inputs,
                    programs,
                    work=work,
                    pto_isa_root=pto_isa_root,
                    capture=capture,
                    device_ids=device_ids,
                ):
                    for name, binding in bindings.items():
                        if name in ("compressed_pool", "split_k", "split_s", "combined_k") or name not in actual:
                            actual[name] = _collect(worker, binding)
                    assert record["delivery"]["foreign_bytes"] > 0
                    assert record["delivery"]["local_bytes"] > 0
                    assert record["delivery"]["measured_bytes"] == 8192
                    assert record["delivery"]["members"] == record["delivery"]["receivers"] == 120
                    assert len(record["delivery"]["zero_incoming_members"]) == 112
                    assert record["writeback"]["publication_payload_bytes"] == 8 * 68
                    assert record["writeback"]["target_payload_bytes"] == 8 * 8 * 136
                    assert record["reader"]["members"] == record["reader"]["receivers"] == 120
                    assert record["reader"]["measured_bytes"] == 16 * 68
                    assert record["reader"]["foreign_bytes"] > 0
                    assert len(record["reader"]["zero_incoming_members"]) == 119
                    evidence.append(record)
                return actual

            application.example(case, run, compare)
            (work / "handoff-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
            return dict(case=case, status="PASS", batches=len(evidence), evidence=evidence)
    finally:
        RuntimeBuilder._LIB_DIR = previous
