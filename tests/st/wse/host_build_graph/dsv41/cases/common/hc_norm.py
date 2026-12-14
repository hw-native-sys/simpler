# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Test producer using actual HC norm outputs and the original HC precision rule.

No source-common function has this fixture role. Downstream cases supply their
existing Host readback function; produced device Endpoints remain the inputs.
"""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.mhc import fixture
from tests.st.wse.host_build_graph.dsv41.cases.hc_qa import golden as hc_golden
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program as hc_program
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa.kernels.orchestration.layout import ARENA_BYTES

__all__ = ["produce", "launch_source"]


def launch_source(worker, handle, batch, config, *, device_ids=(0, 1, 2, 3)):
    """Publish an actual HC norm source without waiting in its caller."""
    operands = fixture(41080 + batch)
    binding = hc_program.deploy(
        worker,
        (operands, "fixed_batch"),
        workspace_offset=batch * 8 * 1024 * 1024,
        global_offset=(64 + 32 * batch) * 1024 * 1024,
        device_ids=device_ids,
    )
    endpoints = binding.output_endpoints["norm"]
    shards = [dict(column=64 * rank, endpoint=endpoints[rank], row_stride_bytes=128) for rank in range(80)]
    completion = hc_program.launch(worker, handle, binding, config)
    source = dict(worker=worker, shape=[8, 5120], dtype="bf16", completion=completion, shards=shards)
    return source, binding, operands


def produce(worker, handle, work, count, config, *, read, device_ids=(0, 1, 2, 3)):
    sources, logical, observed, records = [], [], [], []
    for batch in range(count):
        source, binding, operands = launch_source(worker, handle, batch, config, device_ids=device_ids)
        completion = source["completion"]
        completion.wait(timeout=600)
        endpoints = binding.output_endpoints["norm"]
        assert ARENA_BYTES + binding.observations[0].nbytes < 8 * 1024 * 1024
        assert (batch * 8 * 1024 * 1024 + ARENA_BYTES + binding.observations[0].nbytes) < 16 * 1024 * 1024
        # Device readback is checked independently; downstream references use the original CPU inputs.
        values = np.concatenate(
            [
                (np.frombuffer(read(worker, endpoints[rank].address, 1024), "<u2").astype("<u4") << 16)
                .view("<f4")
                .reshape(8, 64)
                for rank in range(80)
            ],
            axis=1,
        )
        expected = hc_golden.compute(*operands)["norm"]
        verdict = hc_golden.measure(values, expected, hc_golden.RMS_BF16)
        assert verdict["passed"], verdict
        sources.append(source)
        logical.append(expected)
        observed.append(values)
        records.append(
            dict(
                batch=batch,
                producer="hc_qa.norm",
                precision=verdict,
                arena_offset=batch * 8 * 1024 * 1024,
                arena_bytes=ARENA_BYTES,
                observations_bytes=binding.observations[0].nbytes,
                endpoints=[
                    dict(
                        rank=rank,
                        device=endpoint.device_id,
                        core=endpoint.core,
                        address=endpoint.address.base,
                        bytes=endpoint.nbytes,
                    )
                    for rank, endpoint in sorted(endpoints.items())
                ],
            )
        )
    if count == 2:
        assert not np.array_equal(logical[0], logical[1])
    return sources, logical, observed, records
