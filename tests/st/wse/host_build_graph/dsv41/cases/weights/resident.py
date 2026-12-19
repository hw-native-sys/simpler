# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Whole weights projection from actual HC norm Endpoints and public RunHandles."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.mhc import fixture
from tests.st.wse.host_build_graph.dsv41.cases.common.placement import check_arenas, check_endpoint, check_launches
from tests.st.wse.host_build_graph.dsv41.cases.hc_qa import golden as hc_golden
from tests.st.wse.host_build_graph.dsv41.common.host_binding import encode_bf16
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program as hc_program
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa.kernels.orchestration.layout import ARENA_BYTES, FIELDS
from tests.st.wse.host_build_graph.dsv41.operators.weights import program
from tests.st.wse.host_build_graph.dsv41.operators.weights.kernels.orchestration import layout as L

from . import golden
from .runner import _check_reduction, _outputs, _read, compare


def _config(work, name, chip_level):
    config = CallConfig()
    config.enable_chip_swimlane = chip_level
    config.output_prefix = str(work / name)
    return config


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def _read_source(worker, endpoints):
    payloads = [_read(worker, endpoints[rank].address, 1024) for rank in range(80)]
    bits = np.concatenate([np.frombuffer(payload, "<u2").reshape(8, 64) for payload in payloads], axis=1)
    return payloads, bits


def _source(worker, endpoints):
    return dict(
        worker=worker,
        shape=[8, 5120],
        dtype="bf16",
        shards=[
            dict(owner=rank, shape=[8, 64], column=64 * rank, endpoint=endpoints[rank], row_stride_bytes=128)
            for rank in range(80)
        ],
    )


def _placement(binding, deployment):
    records = []
    regions = deployment.transfers.region_binding.regions
    assert len(regions) == 80
    for rank in range(80):
        endpoint = binding.output_endpoints["norm"][rank]
        child, core = deployment.placement[rank]
        assert (endpoint.child, endpoint.core, endpoint.device_id) == (
            rank % 4,
            rank // 4,
            deployment.device_ids[rank % 4],
        )
        assert endpoint.address.base == binding.arenas[rank].base + FIELDS["norm"][0]
        assert endpoint.nbytes == FIELDS["norm"][1] == 1024
        assert deployment.device_ids[child] == binding.device_ids[child]
        assert regions[rank].endpoint == endpoint
        view = deployment.worker.device_memory(worker_id=child)
        source = view.get_base_addr(deviceid=endpoint.device_id, coreid=endpoint.core)
        assert source.identity == endpoint.address.identity
        records.append(
            dict(
                logical_rank=rank,
                column=64 * rank,
                producer=dict(
                    device=endpoint.device_id,
                    child=endpoint.child,
                    core=endpoint.core,
                    field="norm",
                    field_offset=FIELDS["norm"][0],
                    address=endpoint.address.base,
                    bytes=endpoint.nbytes,
                    row_stride_bytes=128,
                ),
                consumer=dict(
                    device=deployment.device_ids[child],
                    child=child,
                    core=core,
                    field="xp",
                    field_offset=L.XP,
                    address=deployment.addresses[rank].base + L.XP,
                    bytes=1024,
                ),
                route="local_sram" if child == endpoint.child else "peer_device_sram",
            )
        )
    assert sum(record["route"] == "local_sram" for record in records) == 40
    assert sum(record["route"] == "peer_device_sram" for record in records) == 40
    assert [sum(record["consumer"]["device"] == device for record in records) for device in deployment.device_ids] == [
        20
    ] * 4
    return records


def _check_consumer(worker, deployment, source_payloads, expected):
    for rank, address in enumerate(deployment.addresses):
        assert _read(worker, address + L.XP, 1024) == source_payloads[rank]
    _check_reduction(worker, deployment)
    actual = _outputs(deployment)["weights"]
    compare(actual, expected, exact=True)
    assert deployment.transfers is not None
    assert deployment.transfers.region_binding.publications == (None,) * 80
    return dict(
        result_sha256=_digest(actual.tobytes()),
        full_reduction_replicas=1,
        final_output_owners=1,
        input_shards=80,
        foreign_publications=0,
    )


def _generation(
    worker,
    hc_handle,
    compiled,
    work,
    generation,
    members,
    previous_addresses,
    *,
    chip_level,
    rows,
    device_ids=(0, 1, 2, 3),
):
    operands = fixture(41080 + generation)
    binding = hc_program.deploy(
        worker, (operands, "fixed_batch"), workspace_offset=0, global_offset=64 * 1024 * 1024, device_ids=device_ids
    )
    endpoints = binding.output_endpoints["norm"]
    source = _source(worker, endpoints)
    oracle_run = hc_program.launch(
        worker, hc_handle, binding, _config(work, f"generation-{generation}-hc-oracle", chip_level)
    )
    oracle_run.wait(timeout=600)
    payloads, bits = _read_source(worker, endpoints)
    values = (bits.astype("<u4") << 16).view("<f4")
    reference = hc_golden.compute(*operands)["norm"]
    precision = hc_golden.measure(values, reference, hc_golden.RMS_BF16)
    assert precision["passed"], precision

    reference_bits = np.frombuffer(encode_bf16(reference), "<u2").reshape(8, 5120)
    fixtures = golden.projection_inputs()
    oracle_fixtures = []
    for rank, data in enumerate(fixtures):
        data["x"] = np.zeros((8, 64), "<u2")
        oracle_fixtures.append(dict(x=reference_bits[:, 64 * rank : 64 * (rank + 1)], w=data["w"]))
    expected = golden.golden("projection_pipeline", oracle_fixtures)
    assert np.any(expected)
    assert not np.array_equal(expected, golden.golden("projection_pipeline", fixtures))
    inputs = dict(
        mode="projection_pipeline",
        fixtures=fixtures,
        weight_members=members,
        resident_cores=80,
        weight_owner=members[37],
        input_source=source,
    )
    producer_config = _config(work, f"generation-{generation}-hc-live", chip_level)
    consumer_config = _config(work, f"generation-{generation}-weights", chip_level)

    # The same real binding recomputes the normalized input on Device. The caller
    # performs no wait, done query, Worker query, copy or registration in between.
    source["completion"] = hc_program.launch(worker, hc_handle, binding, producer_config)
    deployment = program.prepare(
        worker,
        inputs,
        arena_offset=16 * 1024 * 1024,
        placement=rows,
        global_offset=8 * 1024 * 1024,
        build_dir=work / "transfer-build",
        pto_isa_root=None,
        device_ids=device_ids,
    )

    # Successful Host readback after prepare requires producer fence cleanup.
    assert _read_source(worker, endpoints)[0] == payloads
    if rows is not None:
        check_arenas(deployment, rows, members)
        for owner, _, destination, _ in deployment.transfers.receivers:
            rank = members.index(owner)
            child, core = deployment.placement[rank]
            check_endpoint(worker, destination, device_ids, child, core)
            assert destination.address == deployment.addresses[rank] + L.XP
    placement = _placement(binding, deployment)
    assert deployment.outputs["weights"] == [(37, L.RESULT, 512)]
    addresses = [address.base for address in deployment.addresses]
    if previous_addresses is not None:
        assert addresses == previous_addresses
    entry = deployment.register(worker, compiled)
    completion = deployment.launch(entry, config=consumer_config)
    completion.wait(timeout=600)
    if rows is not None:
        # Local delivery feeds projection directly. Only Reduce and Gather
        # need a domain fence before reading another Device's results.
        check_launches(
            consumer_config,
            entry.handle,
            rows,
            [20] * 4,
            group_devices=device_ids,
            fences=2,
            task_order=(20, 20, 1, 20, 1, 20),
        )
    checks = _check_consumer(worker, deployment, payloads, expected)
    assert _read_source(worker, endpoints)[0] == payloads
    return (
        dict(
            generation=generation,
            seed=41080 + generation,
            producer="hc_qa.norm",
            producer_completion_type=type(source["completion"]).__name__,
            precision=precision,
            oracle_source_sha256=_digest(reference_bits.tobytes()),
            observed_source_sha256=_digest(bits.tobytes()),
            source_unchanged_after_prepare=True,
            source_unchanged_after_consumer=True,
            prior_consumer_acknowledged=generation > 0,
            producer_arena_bytes=ARENA_BYTES,
            producer_arena_offset=0,
            producer_global_offset=64 * 1024 * 1024,
            consumer_arena_offset=16 * 1024 * 1024,
            consumer_global_offset=8 * 1024 * 1024,
            source_field=FIELDS["norm"],
            final_output_logical_rank=37,
            final_output_member=members[37],
            placement=placement,
            call_order=[
                "hc.deploy",
                "hc.launch.oracle",
                "oracle.wait",
                "oracle.readback.and_original_hc_precision_check",
                "hc.launch.same_binding.live",
                "weights.prepare.actual_endpoints_and_runhandle",
                "source.readback.after_prepare",
                "weights.launch",
                "consumer.wait.acknowledgement",
                "outputs.source_readback",
            ],
            **checks,
        ),
        addresses,
    )


def run_resident(work, *, placement=None, chip_level=0, platform="wsesim", device_ids=(0, 1, 2, 3)):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(os.environ["DSV41_PROFILE"]).read_text())
    assert profile["hardware"]["core_count"] == 30
    assert profile["hardware"]["pe_per_core"] == 4
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
    worker = None
    try:
        pto = None
        hc_callable = hc_program.build(platform, build_dir=work / "hc-build", pto_isa_root=pto)
        compiled = program.build(platform, build_dir=work / "weights-build", pto_isa_root=pto)
        worker = Worker(
            level=3,
            platform=platform,
            runtime="host_build_graph",
            transport="local",
            device_ids=device_ids,
            num_sub_workers=0,
        )
        hc_handle = worker.register(hc_callable)
        worker.init()
        # Logical K64 ranks retain their source order; only physical placement
        # swaps Device 0/1 within each quartet. Device 2/3 remain local routes.
        members = [rank ^ 1 if rank % 4 < 2 else rank for rank in range(80)]
        records, addresses = [], None
        for generation in range(2):
            record, addresses = _generation(
                worker,
                hc_handle,
                compiled,
                work,
                generation,
                members,
                addresses,
                chip_level=chip_level,
                rows=placement,
                device_ids=device_ids,
            )
            records.append(record)
            (work / "resident-observations.json").write_text(json.dumps(records, indent=2))
        assert records[0]["oracle_source_sha256"] != records[1]["oracle_source_sha256"]
        assert records[0]["result_sha256"] != records[1]["result_sha256"]
        assert records[0]["placement"] == records[1]["placement"]
        return dict(case="resident_hc_norm_live_completion_remap", generations=records, status="PASS")
    finally:
        if worker is not None:
            worker.close()
        RuntimeBuilder._LIB_DIR = previous
