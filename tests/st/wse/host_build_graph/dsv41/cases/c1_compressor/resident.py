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
from tests.st.wse.host_build_graph.dsv41.cases.c2_compressor.placement import check_launches
from tests.st.wse.host_build_graph.dsv41.cases.common import hc_norm
from tests.st.wse.host_build_graph.dsv41.operators.c1_compressor import program
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program as hc_program

from . import golden
from .placement import check_placement
from .runner import _outputs, _read, compare


def run_resident_case(case, work, *, platform="wsesim", chip_level=0, device_ids=(0, 1, 2, 3)):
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
        count = 1 if case == "norm" else 2
        entry = compiled.register(worker, batches=count)
        producer_entry = hc_program.register(worker, platform, build_dir=work / "build-producer", pto_isa_root=pin)
        worker.init()
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(work / "capture")
        sources, values, readbacks, records, producer = hc_norm.produce(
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
        source = sources[-1]["shards"][-1]["endpoint"]
        window = worker.device_memory(worker_id=source.child).get_base_addr(coreid=source.core)
        completion = hc_program.launch(worker, producer_entry, producer, config)
        sources[-1].update(hc_program.resident_norm(producer, completion))
        # The caller keeps both HC generations across the rejected binding and the successful retry.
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
        deployment = program.prepare(worker, inputs, device_ids=device_ids)
        for _ in range(2):
            completion = deployment.launch(entry, config=config)
            deployment.wait(completion, timeout=600)
            for batch in range(count):
                actual = _outputs(deployment, batch)["latent"]
                suffix = f"_{batch}" if count == 2 else ""
                compare(actual, expected["latent" + suffix], atol=1e-5, rtol=1e-4, max_nrms=0.008)
        check_placement(deployment, inputs, _read, sources=sources)
        check_launches(config, entry, deployment, runs=2, expected_rounds=2 * count)
        assert deployment.batches == count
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
        verdict = dict(case=case, status="PASS", producers=records)
        verdict.update(
            sync=sync,
            consumer_members=members,
            resident_mixed_transport_required=count == 2,
            rounds=2,
            producer_preserved=True,
            producer_waited_by_consumer_prepare=True,
            acknowledgement="both batch rows retained through the final observation",
        )
        (work / "resident-verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
        deployment.batch.close()
        retained.close()
        producer["batch"].close()
        return verdict
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous
