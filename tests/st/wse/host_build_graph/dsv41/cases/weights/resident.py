# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Observe two complete weights invocations consuming live HC norm shards."""

import numpy as np
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.mhc import fixture
from tests.st.wse.host_build_graph.dsv41.cases.common.indexer_checks import check_replaced_input
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.hc_qa import golden as hc_golden
from tests.st.wse.host_build_graph.dsv41.common.host_binding import encode_bf16, same_span
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, interleaved_owner, physical_core_id
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program as hc_program
from tests.st.wse.host_build_graph.dsv41.operators.weights import program

from . import golden
from .runner import _check_reduction


def check_resident(work, *, platform, device, remapped):
    cores = tuple(physical_core_id(owner) for owner in range(CORES))
    placement = (
        tuple(
            cores[owner - 30] if 30 <= owner < 60 else cores[owner + 30] if owner < 30 else cores[owner]
            for owner in range(CORES)
        )
        if remapped
        else None
    )
    config = CallConfig()
    config.enable_dep_gen = True
    compiled = program.build(build_dir=work / "weights")
    previous = addresses = None
    with Worker(WorkerSpec(2, device_id=device), platform=platform, runtime="host_build_graph") as worker:
        worker.init()
        for generation in range(2):
            operands = fixture(41080 + generation)
            producer = hc_program.prepare(worker, (operands, "fixed_batch"))
            hc_handle = worker.register(hc_program.build(producer, build_dir=work / "hc"))
            try:
                oracle = hc_program.launch(worker, hc_handle, producer, CallConfig())
                producer["batch"].wait(oracle)
                endpoints = producer.output_endpoints["norm"]
                values = np.concatenate([read(worker, endpoints[r], "bf16", (8, 64)) for r in range(80)], axis=1)
                reference = hc_golden.compute(*operands)["norm"]
                verdict = hc_golden.measure(values, reference, hc_golden.RMS_BF16)
                assert verdict["passed"], verdict
                reference_bits = np.frombuffer(encode_bf16(reference), "<u2").reshape(8, 5120)
                fixtures = golden.projection_inputs()
                expected = golden.golden(
                    "projection_pipeline",
                    [
                        dict(x=reference_bits[:, 64 * rank : 64 * (rank + 1)], w=data["w"])
                        for rank, data in enumerate(fixtures)
                    ],
                )
                for data in fixtures:
                    data["x"] = np.zeros((8, 64), "<u2")
                assert not np.array_equal(expected, golden.golden("projection_pipeline", fixtures))

                run = hc_program.launch(worker, hc_handle, producer, CallConfig())
                source = hc_program.resident_norm(producer, run)
                deployment = program.prepare(
                    worker,
                    dict(mode="projection_pipeline", fixtures=fixtures, input_source=source, weight_owner=37),
                    placement=placement,
                    upstream=producer,
                )
                assert run.finalized
            finally:
                worker.unregister(hc_handle)

            try:
                assert all(
                    (ep.child, ep.core) == (0, physical_core_id(interleaved_owner(rank), placement))
                    for rank, ep in enumerate(deployment.inputs)
                )
                remote = [
                    (endpoints[rank], ep)
                    for rank, ep in enumerate(deployment.inputs)
                    if not same_span(endpoints[rank], ep)
                ]
                assert len(remote) == (40 if remapped else 0)
                if remote:
                    assert tuple(remote) == tuple(deployment.transfers.transfers)
                else:
                    assert deployment.transfers is None
                current = tuple(address.base for address in deployment.addresses)
                if addresses is not None:
                    assert current == addresses
                addresses = current
                config.output_prefix = str(work / f"capture-{generation}")
                entry = compiled.register(deployment)
                completed = deployment.launch(entry, config=config)
                entry.wait(completed, timeout=600)
                for rank, ep in enumerate(deployment.inputs):
                    expected_shard = values[:, 64 * rank : 64 * (rank + 1)]
                    np.testing.assert_array_equal(read(worker, ep, "bf16", (8, 64)), expected_shard)
                    np.testing.assert_array_equal(read(worker, endpoints[rank], "bf16", (8, 64)), expected_shard)
                _check_reduction(worker, deployment)
                result = read(worker, deployment.weight, "bf16", (8, 32))[None]
                np.testing.assert_array_equal(result, expected)
                if previous is not None:
                    assert not np.array_equal(previous, result)
                previous = result
                check_replaced_input(deployment, entry, endpoints[2])
                entry.retire(completed)
            finally:
                deployment.batch.close()
