# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Full-size projection fed by actual HC norm device outputs."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from simpler_setup.tools.wse.group_trace import generate_group_trace
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.compressor import hc_norm
from tests.st.wse.host_build_graph.dsv41.cases.operators.c1_compressor import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.c1_compressor.test_c1_compressor import _outputs, _read
from tests.st.wse.host_build_graph.dsv41.cases.operators.c1_compressor.test_c1_compressor import (
    compare_values as compare,
)
from tests.st.wse.host_build_graph.dsv41.operators.c1_compressor import program


def run_resident_case(work, *, platform="wsesim", chip_level=0, device_ids=(0,)):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    worker = Worker(WorkerSpec(2, device_id=device_ids[0]), platform=platform, runtime="host_build_graph")
    try:
        compiled = program.build(platform, build_dir=work / "build-compressor", pto_isa_root=None)
        worker.init()
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(work / "capture")
        sources, values, readbacks, records, producer = hc_norm.produce(
            worker, work, 1, config, read=_read, device_ids=device_ids
        )
        original = golden.make_inputs("fixed_batch")
        inputs = dict(wk=original["wk"], norm=sources[0])
        expected = golden.reference(dict(original, batches=values))
        members = [4 * (rank // 4) + (1, 0, 2, 3)[rank % 4] for rank in range(80)]
        # Move one projection off its HC source Core to exercise a separate sender Block.
        members[0] = 81
        assert [sum(owner % 4 == child for owner in members) for child in range(4)] == [20] * 4
        inputs["members"] = members
        source = sources[-1]["shards"][-1]["endpoint"]
        window = worker.device_memory(worker_id=source.child).get_base_addr(coreid=source.core)
        # The caller keeps the HC generation across the rejected binding and the successful retry.
        retained = producer["cleanup"].pop_all()
        with pytest.raises(ValueError, match="live SRAM"):
            program.prepare(
                worker,
                inputs,
                arena_offset=source.address.base - window.base,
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
        producer["cleanup"].callback(retained.close)
        deployment = program.prepare(worker, inputs, device_ids=device_ids)
        entry = compiled.register_device(deployment)
        config.enable_dep_gen = True
        for _ in range(2):
            completion = deployment.launch(entry, config=config)
            deployment.wait(completion, timeout=600)
            actual = _outputs(deployment, 0)["latent"]
            compare(actual, expected["latent"], atol=1e-5, rtol=1e-4, max_nrms=0.008)
        assert deployment.batches == 1
        projections = [core for _, core in deployment.placement]
        senders = {s["endpoint"].core for s in sources[0]["shards"]} - set(projections)
        assert len(senders) == 1
        calendar = json.loads((work / "capture/calendar.json").read_text())
        scheduled = [(row["block"], core) for core, rows in enumerate(calendar["cores"]) for row in rows]
        assert sorted(scheduled) == list(enumerate([*projections, *senders]))
        for rows in calendar["cores"]:
            for row in rows:
                assert row["sync_start"] and row["thread_pes"] == [0, 1, 2, 3]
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
        verdict = dict(case="norm", status="PASS", producers=records)
        verdict.update(
            sync=sync,
            consumer_members=members,
            resident_mixed_transport_required=True,
            rounds=2,
            producer_preserved=True,
            producer_waited_by_consumer_prepare=True,
            acknowledgement="HC input retained through the final observation",
        )
        (work / "resident-verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
        worker.unregister(entry)
        deployment.batch.close()
        producer["batch"].close()
        return verdict
    finally:
        worker.close()
