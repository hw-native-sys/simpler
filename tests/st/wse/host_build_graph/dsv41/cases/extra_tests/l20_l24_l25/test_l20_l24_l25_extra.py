# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run the original whole-chain case on the caller's serialized WSE resource."""

from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25 import inputs
from tests.st.wse.host_build_graph.dsv41.multilayers.l20_l24_l25 import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def test_rejected_sram_plan_releases_chain(st_platform, st_device_ids, tmp_path, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    samples = inputs.make_inputs("l20_l24_l25")
    for sample in samples.values():
        sample.remote_expert_outputs = np.zeros((8, 3, 5120), "<u2")
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        baseline = set(worker._fixed_allocations)
        memory = worker.device_memory()
        allocate = type(memory).alloc_local
        allocated = []

        def limited(mem, cores, *, shape, dtype, **options):
            if len(allocated) >= 8:
                window = mem.get_base_addr(coreid=cores[0])
                shape = (window.nbytes + 1,)
            result = allocate(mem, cores, shape=shape, dtype=dtype, **options)
            allocated.extend(result)
            return result

        with (
            patch.object(type(memory), "alloc_local", limited),
            patch.object(worker, "_submit_locked", side_effect=AssertionError("invalid SRAM plan reached launch")),
            pytest.raises((ValueError, MemoryError), match="boundary|exceed|capacity|available"),
        ):
            program.deploy(
                worker,
                samples,
                built=program.build(build_dir=tmp_path / "build"),
                build_dir=tmp_path,
                device_ids=st_device_ids,
            )
        assert len(allocated) == 8 and set(worker._fixed_allocations) == baseline
