# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Protect borrowed C2 cache bytes even when the next writer is an independent operator."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.cache_writeback import program as writeback
from tests.st.wse.host_build_graph.dsv41.operators.k import program as key
from tests.st.wse.host_build_graph.dsv41.operators.retrieval import program as retrieval


@pytest.mark.parametrize("path", ["retrieval", "key", "writeback"])
def test_borrowed_pool_rejects_operator_before_publication(path):
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        pool = np.zeros((128, 320), dtype=np.uint8)
        offset = 1 << 20
        home = worker.device_memory().get_base_addr(memory="global") + offset
        end = home.base + pool.nbytes
        worker._c2_resident = SimpleNamespace(spans=((end - 1, end + 31),))
        try:
            with (
                patch.object(worker, "copy_to", side_effect=AssertionError("overlap reached upload")),
                patch.object(writeback, "SramBinding", side_effect=AssertionError("overlap reached preparation")),
                pytest.raises(ValueError, match="retained C2 storage"),
            ):
                if path == "retrieval":
                    retrieval.bind_main_cache(worker, pool, [0], owners=(0,), offset=offset, page_offset=0)
                elif path == "key":
                    key.upload(worker, home, pool.tobytes())
                else:
                    writeback.prepare(
                        worker,
                        {"pool": pool},
                        None,
                        device_ids=(0,),
                        rows=8,
                        scope=range(120),
                        replicas=range(8),
                        probe=0,
                        k_members=range(8),
                        k_owner=0,
                    )
        finally:
            worker._c2_resident = None
        key.upload(worker, home, pool.tobytes())


def test_k_rechecks_retained_rows_on_existing_cache():
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        cache = key.bind_main_cache(worker, np.zeros((128, 320), "u1"), [0], owners=(0,), offset=0, page_offset=1 << 20)
        home = cache["pool"]["addresses"][0].base
        rows = key.main_updates(worker, cache, (0,), 0, 1)
        worker._c2_resident = SimpleNamespace(spans=((home + 319, home + 320),))
        try:
            with pytest.raises(ValueError, match="retained C2 storage"):
                key.main_updates(worker, cache, (0,), 0, 1)
            with pytest.raises(ValueError, match="retained C2 storage"):
                cache["pool"]["generation"].begin(worker, 0, rows)
            assert key.main_updates(worker, cache, (0,), 1, 1)
        finally:
            worker._c2_resident = None
        assert key.main_updates(worker, cache, (0,), 0, 1) == rows
