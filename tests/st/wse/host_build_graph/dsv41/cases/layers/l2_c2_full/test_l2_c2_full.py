# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""The original full-size l2_c2_full layer case."""

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full.application import (
    cases,
)
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full.runner import run_case
from tests.st.wse.host_build_graph.dsv41.common.index_cache_binding import index_target_spans
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full.kernels.orchestration import deploy as layer
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.mark.parametrize("case", cases)
def test_whole_layer(request, case, tmp_path, st_device_ids):
    run_case(case, tmp_path / case, chip_level=requested_chip_level(request), device_ids=st_device_ids)


def test_delayed_index_writer(request, tmp_path, st_device_ids, monkeypatch):
    """Check the actual L2 host fence and all split replicas before submitting Scan."""
    prepare = layer.index_key.prepare
    publish = layer._publish_key
    checked = []

    def delayed(worker, inputs, **kwargs):
        return prepare(worker, dict(inputs, publish_delay_iters=4096), **kwargs)

    def verify_publication(binding, projection, latent, pages, options):
        previous = binding.completion
        publish(binding, projection, latent, pages, options)
        # Inspect completion before any host copy can synchronize with the worker.
        assert binding.completion is not previous and binding.completion.done
        key = binding.stages["key"]
        assert key.publish_delay_iters == 4096 and key.rows == 4
        worker = binding.worker
        records = read(worker, key.outputs["records"], "u1", (4, 68))
        targets = index_target_spans(worker, pages, options["index_start"] // 2, key.rows)
        for row, spans in enumerate(targets):
            for codes, scales in zip(spans[::4], spans[1::4], strict=True):
                np.testing.assert_array_equal(read(worker, codes, "u1", (64,)), records[row, :64])
                np.testing.assert_array_equal(read(worker, scales, "u1", (4,)), records[row, 64:])
                checked.append((row, codes.child, codes.core))

    monkeypatch.setattr(layer.index_key, "prepare", delayed)
    monkeypatch.setattr(layer, "_publish_key", verify_publication)
    run_case("l2_c2_full", tmp_path / "delayed", chip_level=requested_chip_level(request), device_ids=st_device_ids)
    assert checked == [(row, 0, core) for row in range(4) for core in range(8)]
