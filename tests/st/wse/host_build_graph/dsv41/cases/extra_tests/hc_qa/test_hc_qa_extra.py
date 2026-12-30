# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Verify each physical QA shard and its independent model record."""

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.operators.hc_qa import golden
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def test_resident_fields(tmp_path, st_platform, st_device_ids):
    """Check local and remote resident reads against the producer's exact bytes."""
    operands, _ = golden.make_inputs("sharded")
    inputs = dict(zip(program.OPERANDS, operands, strict=True))
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(program.build(build_dir=tmp_path / "fields"))
        host = worker.register(program.build(build_dir=tmp_path / "producer"))
        source = program.prepare(worker, inputs)
        completion = program.launch(worker, host, source, CallConfig())
        source["batch"].wait(completion, timeout=300)
        expected = {
            name: [read(worker, ep, "u1", (ep.nbytes,)) for ep in outputs.values()]
            for name, outputs in source.output_endpoints.items()
            if name in ("norm", "qa", "coefficients")
        }
        endpoints = source.input_endpoints
        retained = source["cleanup"].pop_all()
        try:
            placement = tuple(30 * region + local for region in range(4) for local in range(30))
            swapped = tuple(core ^ 1 for core in placement)
            for mask, cores in ((1, placement), (2, placement), (3, placement), (3, swapped)):
                values = dict(inputs)
                for i, name in enumerate(("x", "pre_mix")):
                    if mask & (1 << i):
                        values[name] = dict(endpoints=tuple(endpoints[name].values()), completion=completion)
                binding = program.prepare(worker, values, cores=cores)
                batch = binding["batch"]
                try:
                    args = binding["args"]
                    assert (args.tensor_count(), args.scalar_count(), args.scalar(2)) == (320, 13, mask)
                    batch.wait(batch.launch(handle, args, CallConfig()), timeout=300)
                    for rank, frame in enumerate(binding["locations"]["frame"]):
                        assert frame.core == cores[30 * (rank % 4) + rank // 4]
                        for name, offset in (("norm", 5248), ("qa", 49600), ("coefficients", 48832)):
                            reference = expected[name][rank]
                            actual = read(worker, frame.slice(offset, reference.size), "u1", reference.shape)
                            np.testing.assert_array_equal(actual, reference)
                finally:
                    batch.close()
        finally:
            retained.close()
            source["batch"].close()
            worker.unregister(host)
            worker.unregister(handle)
