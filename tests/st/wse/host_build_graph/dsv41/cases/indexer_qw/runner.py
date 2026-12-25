# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Project Q and weights, then gather from the original single weight owner."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.indexer_checks import check_replaced_input
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import check_projection
from tests.st.wse.host_build_graph.dsv41.common import indexer_build, indexer_qw
from tests.st.wse.host_build_graph.dsv41.common.index_traffic import track_transfers

from . import application, golden


def compare(actual, expected, *, exact):
    assert exact and actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def _read_outputs(worker, projection, inputs, rows, device_ids):
    scan = projection.scan_inputs
    queries = indexer_qw.local_scan_q(scan["scan_q"])
    weights = indexer_qw.local_scan_weights(scan["scan_weights"])
    outputs = dict(
        scan_q=np.stack([read(worker, e, "u1", (1, 2176)) for e in queries]),
        scan_weights=np.stack([read(worker, e, "bf16", (1, 32)) for e in weights]),
    )
    if inputs.get("observe_rope"):
        endpoint = projection.projection.frames[queries[0].child, queries[0].core].endpoint("rope")
        outputs["query_rope"] = read(worker, endpoint, "bf16", (1, 32, 128))
    assert len(projection.projection.tables) == 120
    for owner, endpoint in enumerate(queries):
        child, block = divmod(owner, 30)
        assert (endpoint.device_id, endpoint.core) == (
            device_ids[child],
            rows[child][block] if rows is not None else block,
        )
        assert weights[owner].core == endpoint.core
    return outputs


def deploy(worker, inputs, built, work, device_ids, chip_level, remap):
    rows = tuple(tuple((29 - 7 * i + child) % 30 for i in range(30)) for child in range(4)) if remap else None
    projection = indexer_qw.prepare(worker, inputs, device_ids=device_ids, q_placement=rows)
    registration = built.register(projection)
    config = CallConfig()
    config.enable_chip_swimlane = chip_level
    config.enable_dep_gen = True
    config.output_prefix = str(work / "capture")
    completion = registration.launch(projection, config)
    registration.wait(completion, timeout=1800)
    check_projection(Path(config.output_prefix), device_ids, binding=projection, entry=registration.handle)
    outputs = _read_outputs(worker, projection, inputs, rows, device_ids)
    scan = projection.scan_inputs
    ledger = dict(
        frames=track_transfers(q=projection.projection.allocations, weights=projection.delivery.allocations),
        fields=track_transfers(
            weights=(projection.delivery.weight,),
            scan_q=scan["scan_q"].values(),
            scan_weights=scan["scan_weights"].values(),
        ),
        registrations=registration.ledger,
    )
    (work / "indexer.json").write_text(json.dumps(ledger, indent=2) + "\n")
    registration.retire(completion)
    projection.batch.close()
    return outputs


def run_case(case, work, *, chip_level=0, device_ids, remap=False):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    built = indexer_build.build(build_dir=work / "build")
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in device_ids]),
        platform="wsesim",
        runtime="host_build_graph",
        transport="mailbox",
    ) as worker:
        worker.init()
        application.example(
            case, lambda inputs: deploy(worker, inputs, built, work, device_ids, chip_level, remap), compare
        )


def replay_and_rebind(work, device_ids, chip_level):
    """Observe the original, a pure replay and the same changed inputs in two Worker sessions."""
    built = indexer_build.build(build_dir=work / "build")
    devices = tuple(device_ids)
    observed = []

    def run(worker, case, label, repeat):
        data = golden.make_inputs(case)
        expected = golden.reference(data)
        op = indexer_qw.prepare(worker, data, device_ids=devices)
        registration = built.register(op)
        config = CallConfig()
        config.enable_dep_gen = True
        config.enable_chip_swimlane = chip_level
        with patch.object(worker, "copy_to", side_effect=AssertionError("replay performed an initialization")):
            for i in range(repeat):
                config.output_prefix = str(work / f"{label}-{i}")
                completion = registration.launch(op, config)
                registration.wait(completion, timeout=1800)
                check_projection(config.output_prefix, devices, binding=op, entry=registration.handle)
                results = _read_outputs(worker, op, data, None, devices)
                assert set(results) == set(expected)
                for name, value in results.items():
                    compare(value, expected[name], exact=True)
                observed.append(results)
        addresses = tuple((v.child, v.core, v.offset) for pair in op.projection.inputs for v in pair)
        frame = next(f for f in op.projection.frames.values() if f.rank == 0)
        targets = {
            "original": frame.endpoint("weight"),
            "changed": next(iter(op.projection.tables.values()))[0],
            "fresh": op.delivery.tables[0][2],
        }
        check_replaced_input(op, registration, targets[label])
        registration.retire(completion)
        op.batch.close()
        return addresses

    spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices])
    options = dict(platform="wsesim", runtime="host_build_graph", transport="mailbox")
    with Worker(spec, **options) as worker:
        worker.init()
        addresses = run(worker, "fixed_batch", "original", 2)
        assert addresses == run(worker, "query_midpoints", "changed", 1)
    with Worker(spec, **options) as worker:
        worker.init()
        assert addresses == run(worker, "query_midpoints", "fresh", 1)
    first, replay, changed, fresh = observed
    for source, target in ((first, replay), (changed, fresh)):
        assert source.keys() == target.keys()
        for name, value in source.items():
            compare(value, target[name], exact=True)
    assert not np.array_equal(first["scan_q"], changed["scan_q"])
