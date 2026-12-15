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
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.runtime_builder import RuntimeBuilder
from simpler_setup.tools.wse.group_trace import generate_group_trace
from tests.st.wse.host_build_graph.dsv41.cases.common import hc_norm
from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import check_compressor
from tests.st.wse.host_build_graph.dsv41.operators.c1_compressor import program
from tests.st.wse.host_build_graph.dsv41.operators.c1_compressor.kernels.orchestration import layout as L
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program as hc_program

from . import golden
from .runner import _read, _routes, compare


def run_resident_case(case, work, *, platform="wsesim", capture=False, device_ids=(0, 1, 2, 3)):
    if case not in ("norm", "norm_following"):
        raise ValueError("unknown original resident compressor mode")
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
        compiled = program.build(platform, build_dir=work / "build-compressor", pto_isa_root=pin)
        entry = compiled.register(worker)
        producer_entry = hc_program.register(worker, platform, build_dir=work / "build-producer", pto_isa_root=pin)
        worker.init()
        config = CallConfig()
        config.enable_chip_swimlane = 2 if capture else int(os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1")
        config.output_prefix = str(work / "capture")
        count = 1 if case == "norm" else 2
        sources, values, readbacks, records = hc_norm.produce(
            worker, producer_entry, work, count, config, read=_read, device_ids=device_ids
        )
        original = golden.make_inputs("two_batches" if count == 2 else "fixed_batch")
        inputs = dict(wk=original["wk"], norm=sources[0])
        if count == 2:
            inputs["following"] = sources[1]
        logical = dict(original, batches=[(values[batch], original["batches"][batch][1]) for batch in range(count)])
        expected = golden.reference(logical)
        members = [4 * (rank // 4) + (1, 0, 2, 3)[rank % 4] for rank in range(80)] if count == 2 else list(range(80))
        assert [sum(owner % 4 == child for owner in members) for child in range(4)] == [20] * 4
        inputs["members"] = members
        # Every source stays live until the compressor acknowledges consumption.
        source = sources[-1]["shards"][-1]["endpoint"]
        window = worker.device_memory(worker_id=source.child).get_base_addr(coreid=source.core)
        with pytest.raises(ValueError, match="live SRAM"):
            program.prepare(
                worker,
                inputs,
                arena_offset=source.address.base - window.base,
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
            worker, inputs, build_dir=work / "build-transfer", pto_isa_root=pin, device_ids=device_ids
        )
        routes, transfers = [], []
        for round_index in range(2):
            for batch in range(count):
                completion = deployment.launch_batch(entry, batch, config=config)
                completion.wait(timeout=600)
                # The non-collect projection is private and reused after the batch fence.
                actual = np.stack(
                    [
                        np.frombuffer(
                            _read(worker, deployment.addresses[row] + L.PARTIAL + row * 2048, 2048), "<f4"
                        ).reshape(1, 512)
                        for row in range(8)
                    ]
                )
                suffix = f"_{batch}" if count == 2 else ""
                compare(actual, expected["latent" + suffix], atol=1e-5, rtol=1e-4, max_nrms=0.008)
                route = deployment.transfers.verify(worker)
                assert route["measured_bytes"] == 80 * 8 * 128
                assert route["local_bytes"] > 0
                if count == 2:
                    assert route["foreign_bytes"] > 0
                transfers.append(dict(round=round_index, batch=batch, route=route))
                routes.append(dict(round=round_index, batch=batch, **_routes(deployment)))
        check_compressor(work / "capture", entry, device_ids, members, batches=2 * count, collect=False)
        # Original non-collect batches reuse one projection arena after consumption.
        assert len(deployment.metadata["batch_bindings"]) == count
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
        sync = {"status": "not requested"}
        if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1":
            trace = generate_group_trace(work / "capture")
            sync = trace["metadata"]
            assert sync["status"] == "complete" and sync["kernel_intervals"] > 0, sync
            kernels = [event["args"] for event in trace["traceEvents"] if event.get("cat") == "wse.kernel"]
            assert {event["device_id"] for event in kernels} == set(device_ids)
            (work / "resident-sync.perfetto.json").write_text(json.dumps(trace))
        verdict = dict(case=case, status="PASS", producers=records, routes=routes, transfers=transfers)
        verdict.update(
            sync=sync,
            consumer_members=members,
            resident_mixed_transport_required=count == 2,
            rounds=2,
            producer_preserved=True,
            producer_waited_by_consumer_prepare=True,
            acknowledgement="completed invocation and output reads before arena reuse",
        )
        (work / "resident-verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
        return verdict
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous
