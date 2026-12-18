# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Full-size original compressor modes fed by actual HC norm device outputs."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from simpler_setup.runtime_builder import RuntimeBuilder
from simpler_setup.tools.wse.group_trace import generate_group_trace
from tests.st.wse.host_build_graph.dsv41.cases.c2_cache_writeback import golden as cache_golden
from tests.st.wse.host_build_graph.dsv41.cases.common import hc_norm
from tests.st.wse.host_build_graph.dsv41.cases.common.placement import check_arenas, check_endpoint, check_launches
from tests.st.wse.host_build_graph.dsv41.common.c1_cache import bind_main_cache, cache_slots
from tests.st.wse.host_build_graph.dsv41.operators.c2_compressor import program
from tests.st.wse.host_build_graph.dsv41.operators.c2_compressor.kernels.orchestration import layout as L
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program as hc_program

from . import golden
from .runner import _outputs, _read, compare


def _check_resident_placement(deployment, placement, members, sources):
    check_arenas(deployment, placement, members)
    for batch, plan in enumerate(deployment.metadata["batch_transfers"]):
        for rank, _, destination, _ in plan.receivers:
            child, core = deployment.placement[rank]
            check_endpoint(deployment.worker, destination, deployment.device_ids, child, core)
            assert destination.address == deployment.addresses[rank] + (L.FOLLOWING if batch else L.X)
            assert (
                sources[batch]["shards"][rank]["endpoint"]
                is deployment.metadata["batch_bindings"][batch]["shards"][rank]["endpoint"]
            )


def run_resident_case(case, work, *, platform="wsesim", chip_level=0, placement=None, device_ids=(0, 1, 2, 3)):
    if case not in ("norm", "norm_following", "norm_following_main_cache"):
        raise ValueError("unknown original resident compressor mode")
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(os.environ["DSV41_PROFILE"]).read_text())
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
    pin = None
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in device_ids]),
        platform=platform,
        runtime="host_build_graph",
        transport="mailbox",
    )
    try:
        compiled = program.build(platform, build_dir=work / "build-compressor", pto_isa_root=pin)
        entry = compiled.register(worker)
        producer_entry = hc_program.register(worker, platform, build_dir=work / "build-producer", pto_isa_root=pin)
        worker.init()
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(work / "capture")
        count = 1 if case == "norm" else 2
        sources, values, readbacks, records = hc_norm.produce(
            worker, producer_entry, work, count, config, read=_read, device_ids=device_ids
        )
        logical = golden.make_inputs("two_batches" if count == 2 else "fixed_batch")
        logical["x"] = values[0]
        inputs = dict(logical, norm=sources[0])
        inputs.pop("x")
        if count == 2:
            logical["following"] = values[1]
            inputs["following"] = sources[1]
        members = [4 * (rank // 4) + (1, 0, 2, 3)[rank % 4] for rank in range(80)] if count == 2 else list(range(80))
        assert [sum(owner % 4 == child for owner in members) for child in range(4)] == [20] * 4
        cache = None
        if case == "norm_following_main_cache":
            cache_reference = cache_golden.make_inputs("cross_page_two_batches")
            for batch, value in enumerate(values):
                cache_reference["batches"][batch]["x"] = value
            logical.update(cache_reference["compressor"], start=cache_reference["batches"][0]["start"])
            inputs.update(cache_reference["compressor"], start=logical["start"])
            cache = bind_main_cache(
                worker,
                cache_reference["pool"],
                cache_reference["main"],
                owners=tuple(range(4)),
                offset=0,
                page_offset=2 * 1024 * 1024,
                device_ids=device_ids,
            )
            inputs["main_cache"] = cache
            inputs["main_rotation"] = np.concatenate([data["rotation"] for data in cache_reference["batches"]])
            with pytest.raises(ValueError, match="main_rotation shape"):
                program.prepare(
                    worker,
                    dict(inputs, main_rotation=inputs["main_rotation"][:4]),
                    members=members,
                    build_dir=work / "build-transfer",
                    pto_isa_root=pin,
                    device_ids=device_ids,
                )
            np.testing.assert_array_equal(
                np.frombuffer(_read(worker, cache["pool"]["addresses"][0], cache["pool"]["nbytes"]), "u1").reshape(
                    cache_reference["pool"].shape
                ),
                cache_reference["pool"],
            )
            expected_pool = cache_golden.reference(cache_reference)["compressed_pool"][0]
            slots = cache_slots(cache_reference["main"], len(expected_pool), logical["start"] // 2, 8)
            assert len(set(map(int, slots))) == 8
            untouched = np.ones(len(expected_pool), dtype=bool)
            untouched[slots] = False
        # Every source stays live until the compressor acknowledges consumption.
        source = sources[-1]["shards"][-1]["endpoint"]
        window = worker.device_memory(worker_id=source.child).get_base_addr(coreid=source.core)
        with pytest.raises(ValueError, match="live SRAM"):
            program.prepare(
                worker,
                inputs,
                arena_offset=source.address.base - window.base,
                placement=placement,
                members=members,
                build_dir=work / "build-transfer",
                pto_isa_root=pin,
                device_ids=device_ids,
            )
        for batch, source_binding in enumerate(sources):
            observed = np.concatenate(
                [
                    (np.frombuffer(_read(worker, shard["endpoint"].address, 1024), "<u2").astype("<u4") << 16)
                    .view("<f4")
                    .reshape(8, 64)
                    for shard in source_binding["shards"]
                ],
                axis=1,
            )
            np.testing.assert_array_equal(observed, readbacks[batch])
        # The same deterministic producer is live; prepare must fence it before control access.
        live_source, _binding, _operands = hc_norm.launch_source(
            worker, producer_entry, count - 1, config, device_ids=device_ids
        )
        sources[-1].update(live_source)
        deployment = program.prepare(
            worker,
            inputs,
            placement=placement,
            members=members,
            build_dir=work / "build-transfer",
            pto_isa_root=pin,
            device_ids=device_ids,
        )
        cache_checks = []
        expected = golden.reference(logical)
        for round_index in range(2):
            deployment.launch(entry, config=config).wait(timeout=600)
            if logical["start"] & 1:
                carry = np.frombuffer(_read(worker, deployment.addresses[0] + L.CARRY, 4096), "<f4").reshape(2, 512)
                np.testing.assert_array_equal(carry, logical["state"])
            actual = _outputs(deployment)
            for name, value in expected.items():
                if name == "c2_state":
                    compare(actual[name], value, atol=1e-5, rtol=1e-4, max_nrms=0.008)
                else:
                    compare(actual[name], value, atol=0.002, rtol=0.016, max_nrms=0.008)
            if cache is not None:
                actual_pool = np.frombuffer(
                    _read(worker, cache["pool"]["addresses"][0], cache["pool"]["nbytes"]), "u1"
                ).reshape(expected_pool.shape)
                np.testing.assert_array_equal(actual_pool, expected_pool)
                np.testing.assert_array_equal(actual_pool[untouched], cache_reference["pool"][untouched])
                cache_checks.append(
                    dict(
                        round=round_index,
                        exact=True,
                        records=8,
                        rotation_rows=8,
                        slots=list(map(int, slots)),
                        untouched_records=int(untouched.sum()),
                    )
                )
        assert deployment.options["batches"] == count
        for batch, source_binding in enumerate(sources):
            observed = np.concatenate(
                [
                    (np.frombuffer(_read(worker, shard["endpoint"].address, 1024), "<u2").astype("<u4") << 16)
                    .view("<f4")
                    .reshape(8, 64)
                    for shard in source_binding["shards"]
                ],
                axis=1,
            )
            np.testing.assert_array_equal(observed, readbacks[batch])
        if placement is not None:
            _check_resident_placement(deployment, placement, members, sources)
            check_launches(config, entry, placement, [20] * (2 * (3 * count + 1)), group_devices=device_ids)
        sync = {"status": "not requested"}
        if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1":
            trace = generate_group_trace(work / "capture")
            sync = trace["metadata"]
            assert sync["status"] == "complete" and sync["kernel_intervals"] > 0, sync
            kernels = [event["args"] for event in trace["traceEvents"] if event.get("cat") == "wse.kernel"]
            assert {event["device_id"] for event in kernels} == set(device_ids)
            (work / "resident-sync.perfetto.json").write_text(json.dumps(trace))
        verdict = dict(case=case, status="PASS", producers=records, cache=cache_checks)
        verdict.update(
            sync=sync,
            consumer_members=members,
            resident_mixed_transport_required=count == 2,
            rounds=2,
            state_contract="same invocation replay; original input carry remains separate from output state",
            producer_preserved=True,
            producer_waited_by_consumer_prepare=True,
            acknowledgement="completed invocation and output reads before arena reuse",
        )
        (work / "resident-verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
        return verdict
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous
