# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Observe two complete weights invocations consuming live HC norm shards."""

import struct
from contextlib import contextmanager

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig
from simpler.worker import RunReclamationUnconfirmed

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import fixture
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import bf16_bits
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import (
    CORES,
    interleaved_owner,
    physical_core_id,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import (
    read,
    same_span,
    unregister,
    upload,
)
from tests.st.wse.host_build_graph.dsv41.cases.operators.hc_qa import golden as hc_golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.indexer_head_weights import golden, inputs
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program as hc_program
from tests.st.wse.host_build_graph.dsv41.operators.indexer_head_weights import program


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
    compiled = None
    previous = addresses = None
    with Worker(WorkerSpec(2, device_id=device), platform=platform, runtime="host_build_graph") as worker:
        worker.init()
        for generation in range(2):
            operands = fixture(41080 + generation)
            producer = hc_program.prepare(worker, (operands, "fixed_batch"))
            with _registration(
                worker, producer["batch"], hc_program.build(producer, build_dir=work / "hc")
            ) as hc_handle:
                oracle = hc_program.launch(worker, hc_handle, producer, CallConfig())
                producer["batch"].wait(oracle)
                endpoints = producer.output_endpoints["norm"]
                values = np.concatenate([read(worker, endpoints[r], "bf16", (8, 64)) for r in range(80)], axis=1)
                reference = hc_golden.compute(*operands)["norm"]
                verdict = hc_golden.measure(values, reference, hc_golden.RMS_BF16)
                assert verdict["passed"], verdict
                reference_bits = bf16_bits(reference).reshape(8, 5120)
                fixtures = inputs.projection_inputs()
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
                current = tuple(ep.address.base for ep in deployment.allocations)
                if addresses is not None:
                    assert current == addresses
                addresses = current
                config.output_prefix = str(work / f"capture-{generation}")
                if compiled is None:
                    compiled = program.build(deployment, build_dir=work / "weights")
                with _registration(worker, deployment.batch, compiled) as entry:
                    completed = deployment.launch(entry, config=config)
                    deployment.batch.wait(completed, timeout=600)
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
                    last = endpoints[2].slice(1023, 1)
                    value = int(read(worker, last, "u1", (1,))[0])
                    deployment.before_write(last)
                    upload(worker, last.address, bytes([value ^ 1]))
                    with pytest.MonkeyPatch.context() as guard:
                        guard.setattr(
                            worker, "_submit_locked", lambda *_, **kw: pytest.fail("stale HC normalization submitted")
                        )
                        with pytest.raises(ValueError, match="generation"):
                            deployment.validate()
                        with pytest.raises(ValueError, match="generation"):
                            deployment.launch(entry)
            finally:
                if getattr(worker, "_dsv41_pending", None) is None:
                    deployment.batch.close()


def _check_reduction(worker, deployment):
    home = deployment.owner
    assert home == 37
    order = [home, *(r for r in range(80) if r != home)]
    for r, ws in enumerate(deployment.allocations):
        assert ws.nbytes == 17408 + 1024 * (r == home)
        assert ws.core == deployment.inputs[r].core
        raw = read(worker, ws.slice(64, 324), "u1", (324,))
        assert struct.unpack_from("<I", raw)[0] == order.index(r)
        for i, rank in enumerate(order):
            peer = deployment.inputs[rank]
            assert struct.unpack_from("<I", raw, 4 + i * 4) == (peer.core,)
    owner = deployment.allocations[home]
    assert deployment.weight.core == owner.core
    total = read(worker, owner.slice(17408, 1024), "u1", (1024,))
    for t in range(8):
        np.testing.assert_array_equal(
            read(worker, owner.slice(17408 + 128 * t, 128), "u1", (128,)), total[128 * t : 128 * t + 128]
        )


@contextmanager
def _registration(worker, batch, binary):
    handle = worker.register(binary)
    try:
        yield handle
    except BaseException as exc:
        if (
            isinstance(exc, RunReclamationUnconfirmed)
            or batch._state in ("running", "quarantined", "interrupted")
            and not batch._reclaimed
        ):
            worker._dsv41_pending = (batch, handle)
        else:
            unregister(worker, handle, propagate=False)
        raise
    else:
        unregister(worker, handle)
