# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Run the original full operator acceptance criteria and verify actual tagged DMA routes."""

import os
from collections import Counter
from functools import partial

import numpy as np
import pytest
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.collective_trace import transfers
from tests.st.wse.host_build_graph.dsv41.cases.k import runner as k
from tests.st.wse.host_build_graph.dsv41.common.collective.transport import Plan
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Edge, Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.k_collective import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def latent_producer(worker, inputs, mode, memories, *, device_ids, work):
    # Keep the producer on a different Device from the latent row owner.
    payload = np.ascontiguousarray(inputs["x"]).tobytes()
    source, destination = (
        Endpoint(memories[child].get_base_addr(coreid=20) + 0x900000, len(payload), child, 20, device_ids[child])
        for child in (1, 2)
    )
    upload(worker, source.address, payload)
    upload(worker, destination.address, bytes(len(payload)))
    plan = Plan([Edge(source, destination)], memories, device_ids, "KProducer")
    handle = plan.register(worker, build_dir=work / "producer-build")
    config = CallConfig()
    config.enable_chip_swimlane = 2
    config.output_prefix = str(work / "capture-producer")
    ready = worker.submit(lambda orch, _args, _config: plan.launch(orch, handle, config))
    latent = dict(dtype="bf16", rows=8, cols=512, owner=80, endpoint=destination, ready_after_task=ready)
    return (
        dict(inputs, k_members=(5, 31, 62, 93, 17, 44, 75, 106), k_owner=62, kernel_id=4, latent_source=latent),
        None,
        None,
    )


@pytest.mark.parametrize("split", [False, True], ids=["reduce", "reduce-scatter"])
@pytest.mark.parametrize("source", [None, "external", "latent", "cache"])
def test_indexer_k(monkeypatch, tmp_path, st_device_ids, split, source):
    monkeypatch.setattr(k.program, "build", partial(program.build, split=split))
    monkeypatch.setattr(k.program, "prepare", program.prepare)
    if source == "latent":
        monkeypatch.setattr(k, "_binding_mode", partial(latent_producer, work=tmp_path))
    k.run_case(
        "pipeline",
        tmp_path,
        chip_level=2,
        profile=os.environ["DSV41_PROFILE"],
        device_ids=st_device_ids,
        source_mode=source,
    )
    expected = {(112, 512): 112, (113, 512): 14} if split else {(111, 512): 112, (113, 4096): 2}
    remote = {}
    if source == "external":
        expected[115, 1024] = 16
        remote[115] = 12
    elif source == "latent":
        expected[115, 128] = 128
        remote[115] = 128
        assert transfers(tmp_path, "capture-producer", cross_device={117: 2}) == Counter({(117, 8192): 2})
    elif source == "cache":
        expected[116, 64] = expected[116, 4] = 128
        remote[116] = 192
    assert transfers(tmp_path, cross_device=remote) == Counter(expected)
