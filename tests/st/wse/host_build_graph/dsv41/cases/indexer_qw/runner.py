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

import numpy as np
from simpler import Worker
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import check_projection
from tests.st.wse.host_build_graph.dsv41.common import indexer_build, indexer_qw
from tests.st.wse.host_build_graph.dsv41.common.deployment import require_die
from tests.st.wse.host_build_graph.dsv41.common.index_traffic import track_transfers

from . import application


def compare(actual, expected, *, exact):
    assert exact and actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def deploy(worker, inputs, built, work, device_ids):
    memories = require_die(worker, device_ids)
    operands = indexer_qw.make_qw_inputs(inputs, 120)
    projection = indexer_qw.prepare(worker, operands, built=built, device_ids=device_ids, build_dir=work / "input")
    scan, plan = indexer_qw.prepare_scan(
        worker, projection, memories, device_ids=device_ids, global_offset=projection.next_global_offset
    )
    registration = projection.register(built, build_dir=work / "transport")
    handles = built.exchange.register(worker, plan.counts, kernel_id=plan.kernel_id)
    config = CallConfig()
    config.enable_chip_swimlane = 1
    config.output_prefix = str(work / "capture")

    def launch(orch, _args, _config):
        ready = projection.launch_into(orch, registration, config)
        return plan.launch(orch, handles, config, dependencies=ready)

    completion = worker.submit(launch)
    completion.wait(timeout=1800)
    check_projection(Path(config.output_prefix), device_ids, scan=True)
    queries = indexer_qw.local_scan_q(scan["scan_q"])
    weights = indexer_qw.local_scan_weights(scan["scan_weights"])
    outputs = dict(
        scan_q=np.stack([read(worker, e, "u1", (1, 2176)) for e in queries]),
        scan_weights=np.stack([read(worker, e, "bf16", (1, 32)) for e in weights]),
    )
    if inputs.get("observe_rope"):
        endpoint = projection.q_binding.fields[0, "destination"].slice(
            operands["q_inputs"]["phase_stride"] + 64, 32 * 128 * 2
        )
        outputs["query_rope"] = read(worker, endpoint, "bf16", (1, 32, 128))
    routes = [p.verify(worker) for p in projection.q_binding.gathers]
    assert len(routes) == 2 and all(row["local_bytes"] > 0 and row["foreign_bytes"] > 0 for row in routes)
    assert routes[1]["measured_bytes"] == 120 * 32 * 128 * 2
    regions = projection.q_binding.gathers[1].region_binding
    assert sum(r.endpoint.nbytes for r in regions.regions) == 8 * 32 * 128 * 2
    delivery = plan.verify(worker)
    assert delivery["regions"] == 1 and delivery["receivers"] == 120
    assert delivery["local_bytes"] == 30 * 64 and delivery["foreign_bytes"] == 90 * 64
    assert all((e.device_id, e.core) == (device_ids[owner // 30], owner % 30) for owner, e in enumerate(queries))
    ledger = dict(
        routes=routes,
        delivery=delivery,
        frames=projection.frames,
        fields=track_transfers(
            q_records=projection.q["records"].values(),
            weights=(projection.weight,),
            scan_q=scan["scan_q"].values(),
            scan_weights=scan["scan_weights"].values(),
        ),
        registrations=registration.ledger,
    )
    (work / "indexer.json").write_text(json.dumps(ledger, indent=2) + "\n")
    registration.retire(completion)
    for handle in handles.values():
        worker.unregister(handle)
    return outputs


def run_case(case, work, *, device_ids):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    built = indexer_build.add_qw(build_dir=work / "build")
    with Worker(
        level=3,
        platform="wsesim",
        runtime="host_build_graph",
        transport="local",
        device_ids=device_ids,
        num_sub_workers=0,
    ) as worker:
        worker.init()
        application.example(case, lambda inputs: deploy(worker, inputs, built, work, device_ids), compare)
