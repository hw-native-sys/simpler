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


def _planned_transfer(plan, records):
    """Count plan edges. Byte totals are the declared payloads, not captured traffic."""
    copies = nbytes = consumed = 0
    for group in plan.publications:
        for batch in group.values():
            for source, _snapshot, _core in batch:
                copies += 1
                nbytes += int(np.prod(source.shapes))
    # Every split/combined target in this aligned domain reads the producer's SRAM.
    producer = records.tensor()
    for group in plan.consumptions:
        for batch in group.values():
            for source, _destination, _core in batch:
                assert source.buffer.identity == producer.buffer.identity
                row, offset = divmod(source.byte_offset - producer.byte_offset, 68)
                assert 0 <= row < records.nbytes // 68
                assert (offset, tuple(source.shapes)) in ((0, (64,)), (64, (4,)))
                consumed += 1
    return copies, nbytes, consumed


def _check_placement(bindings, run, blocks, scope, devices, *, k_members, k_owner, publish_delay_iters):
    key = run["index"]
    assert key.members == k_members and key.owner == k_owner
    assert key.publish_delay_iters == publish_delay_iters
    if publish_delay_iters:
        writer = key.outputs["records"]
        for field in ("split_k", "split_s"):
            replicas = {(record["device"], record["core"]) for record in key.traffic[field]}
            assert (writer.device_id, writer.core) not in replicas
        assert (writer.device_id, writer.core) == (devices[0], 11)
    cores = range(8, 16) if publish_delay_iters else range(8)
    assert [(e.child, e.core) for e in key.outputs["input_k64"]] == [(0, core) for core in cores]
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
        config.enable_chip_swimlane = chip_level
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
            publish_delay_iters = inputs.get("publish_delay_iters", 0)
            check_cache_writeback(
                work / "capture",
                device_ids,
                len(inputs["batches"]),
                compressed="latent" not in inputs,
                scan=scan is not None,
                delayed_writer=bool(publish_delay_iters),
            )
            blocks = tuple(range(8)) if scan else application.CACHE_OWNERS
            replicas = [scope[block] for block in blocks]
            k_members = tuple(scope[b] for b in inputs.get("k_members", range(8)))
            k_owner = scope[inputs["k_owner"]] if "k_owner" in inputs else k_members[0]
            for run in runs:
                probe = _check_placement(
                    bindings,
                    run,
                    blocks,
                    scope,
                    device_ids,
                    k_members=k_members,
                    k_owner=k_owner,
                    publish_delay_iters=publish_delay_iters,
                )
                key = run["index"]
                delivery = None
                if key.delivery is not None:
                    assert key.delivery.members == len(key.delivery.receivers) == 120
                    delivery = dict(members=key.delivery.members, receivers=len(key.delivery.receivers))
                latest_plan = run["latest"]
                incoming = {rank for rank, _reference, _destination, data in latest_plan.receivers if data}
                assert latest_plan.members == len(latest_plan.receivers) == 120
                assert incoming == {application.PROBE_BLOCK}
                producer = key.traffic["records"][0]["device"]
                remote = [
                    owner
                    for owner, record in zip(replicas, key.traffic["split_k"], strict=True)
                    if record["device"] != producer
                ]
                copies, nbytes, consumptions = _planned_transfer(key.writeback, key.outputs["records"])
                observations.append(
                    dict(
                        batch=run["batch"],
                        delivery=delivery,
                        latest=dict(members=latest_plan.members, incoming=sorted(incoming)),
                        placement=key.placement,
                        probe=probe,
                        replicas=replicas,
                        traffic=key.traffic,
                        writeback=dict(
                            remote_replicas=remote,
                            publication_copies=copies,
                            planned_remote_bytes=nbytes,
                            consumption_copies=consumptions,
                        ),
                    )
                )
            if scan is not None:
                assert scan["delivery_members"] == 120 and scan["query_gathers"] >= 1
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
