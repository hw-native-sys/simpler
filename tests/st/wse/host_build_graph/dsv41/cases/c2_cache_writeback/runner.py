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
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import check_cache_writeback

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


def _check_placement(bindings, run, blocks, scope, devices):
    key = run["index"]
    assert key.members == scope[:8] and key.owner == scope[0]
    assert [(e.child, e.core) for e in key.outputs["input_k64"]] == [(0, rank) for rank in range(8)]
    if key.delivery is not None:
        regions = key.delivery.region_binding.regions
        assert tuple(region.member for region in regions) == scope[:8]
        dense = sorted(scope[:80])
        for region in regions:
            slot = dense.index(region.member)
            assert (region.endpoint.device_id, region.endpoint.core) == (devices[slot % 4], slot // 4)
            assert region.endpoint.nbytes == 4 * 128
    for field in ("split_k", "split_s", "combined_k"):
        binding = bindings[field]
        assert binding["owners"] == blocks
        for block, record in zip(blocks, key.traffic[field], strict=True):
            child, core = divmod(scope[block], 30)
            assert (record["device"], record["core"]) == (devices[child], core)
            assert record["address"] == binding["addresses"][block].base
    latest = bindings[f"latest_{run['batch']}"]
    (probe,) = latest["endpoints"]
    owner = scope[application.PROBE_BLOCK]
    child, core = divmod(owner, 30)
    assert latest["owners"] == (owner,)
    assert (probe.child, probe.core, probe.device_id) == (child, core, devices[child])
    for region in run["latest"].region_binding.regions:
        assert (region.endpoint.child, region.endpoint.core) == divmod(scope[region.member], 30)
    return dict(owner=owner, device=probe.device_id, core=probe.core)


def run_case(
    case,
    work,
    *,
    platform="wsesim",
    capture=False,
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
        programs = application.build_spec(platform, work, pin=pin, k_postprocess=k_postprocess)
        worker.init()
        config = CallConfig()
        config.enable_chip_swimlane = 2 if capture else int(os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1")
        config.output_prefix = str(work / "capture")
        observations = []

        def run(inputs):
            bindings, runs, scan = application.deploy(
                worker,
                inputs,
                programs=programs,
                work=work,
                pin=pin,
                config=config,
                device_ids=device_ids,
                scope_owners=scope,
            )
            check_cache_writeback(
                work / "capture",
                device_ids,
                len(inputs["batches"]),
                compressed="latent" not in inputs,
                scan=scan is not None,
            )
            blocks = tuple(range(8)) if scan else application.CACHE_OWNERS
            replicas = [scope[block] for block in blocks]
            for run in runs:
                probe = _check_placement(bindings, run, blocks, scope, device_ids)
                key = run["index"]
                delivery = key.delivery.verify(worker) if key.delivery is not None else None
                if delivery is not None:
                    assert delivery["members"] == delivery["receivers"] == 120
                    assert delivery["measured_bytes"] == 8 * 4 * 128
                    local = sum(region.endpoint.child == 0 for region in key.delivery.region_binding.regions)
                    assert (
                        delivery["local_bytes"] == local * 4 * 128
                        and delivery["foreign_bytes"] == (8 - local) * 4 * 128
                    )
                    assert len(delivery["zero_incoming_members"]) == 112
                writeback = key.writeback.verify(worker)
                remote = sum(owner // 30 != 0 for owner in replicas)
                assert writeback["publication_payload_bytes"] == (4 * 68 if remote else 0), writeback
                assert writeback["target_payload_bytes"] == 4 * 8 * 136, writeback
                assert writeback["foreign_payload_bytes"] == 4 * remote * 136, writeback
                latest = run["latest"].verify(worker)
                assert latest["members"] == latest["receivers"] == 120 and latest["measured_bytes"] == 16 * 68
                assert set(latest["zero_incoming_members"]) == set(range(120)) - {application.PROBE_BLOCK}
                local = sum(owner // 30 == probe["owner"] // 30 for owner in replicas)
                assert latest["local_bytes"] == local * 136 and latest["foreign_bytes"] == (8 - local) * 136
                observations.append(
                    dict(
                        batch=run["batch"],
                        delivery=delivery,
                        writeback=writeback,
                        latest=latest,
                        placement=key.placement,
                        probe=probe,
                        replicas=replicas,
                        traffic=key.traffic,
                    )
                )
            if scan is not None:
                assert scan["delivery"]["measured_bytes"] == 120 * 64
                assert all(scan["retrieval"]["routes"].values())
                observations.append(scan)
            return {name: _read_binding(worker, name, binding) for name, binding in bindings.items()}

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
