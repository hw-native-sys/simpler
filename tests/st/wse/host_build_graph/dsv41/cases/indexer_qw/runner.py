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
from simpler import Worker, WorkerSpec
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


def deploy(worker, inputs, built, work, device_ids, chip_level, remap):
    memories = require_die(worker, device_ids)
    operands = indexer_qw.make_qw_inputs(inputs, 120)
    rows = tuple(tuple((29 - 7 * i + child) % 30 for i in range(30)) for child in range(4)) if remap else None
    projection = indexer_qw.prepare(
        worker, operands, built=built, device_ids=device_ids, build_dir=work / "input", q_placement=rows
    )
    scan, plan = indexer_qw.prepare_scan(
        worker, projection, memories, device_ids=device_ids, global_offset=projection.next_global_offset
    )
    registration = projection.register(built, build_dir=work / "transport")
    handles = built.exchange.register(worker, plan.counts, kernel_id=plan.kernel_id)
    config = CallConfig()
    config.enable_chip_swimlane = chip_level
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
    assert len(projection.q_binding.gathers) == 2
    for owner, endpoint in enumerate(queries):
        child, block = divmod(owner, 30)
        assert (endpoint.device_id, endpoint.core) == (device_ids[child], rows[child][block] if remap else block)
        assert weights[owner].core == endpoint.core
    ledger = dict(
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


def run_case(case, work, *, chip_level=0, device_ids, remap=False):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    built = indexer_build.add_qw(build_dir=work / "build")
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
