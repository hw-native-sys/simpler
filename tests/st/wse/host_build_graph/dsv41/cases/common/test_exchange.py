# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Byte boundaries of four-PE region gathers."""

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.common import peer_binding
from tests.st.wse.host_build_graph.dsv41.common.exchange import native
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.device_count(4, aligned=True),
    pytest.mark.runtime("host_build_graph"),
]


def test_unaligned_segment_tails(request, tmp_path, st_device_ids, st_platform):
    program = native.build(platform=st_platform, build_dir=str(tmp_path / "exchange"))
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    ) as worker:
        worker.init()
        memories = tuple(worker.device_memory(worker_id=child) for child in range(4))

        def endpoint(child, offset, size):
            return Endpoint(memories[child].get_base_addr(coreid=0) + offset, size, child, 0, st_device_ids[child])

        payload = bytes(range(256)) * 3
        source = endpoint(0, 0, len(payload))
        native.upload(worker, source.address, payload)
        # Four PEs split each span into 127, 128 or 129 bytes per PE.
        spans = [(0, 7, 1, 1), (0, 3, 5, 508), (0, 5, 519, 512), (0, 1, 1033, 516)]
        expected = bytearray([0xA5] * 1600)
        target = endpoint(1, 0, len(expected))
        native.upload(worker, target.address, bytes(expected))
        for _, start, offset, size in spans:
            expected[offset : offset + size] = payload[start : start + size]
        idle = endpoint(0, 2048, 64)
        plan = native.prepare_regions(
            worker,
            [peer_binding.Region(0, 0, source)],
            [(0, idle, idle, []), (1, target, target, spans)],
            memories,
            members=2,
            device_ids=st_device_ids,
            global_offset=0,
            local_barriers=False,
        )
        handles = program.register(worker, plan.counts)
        config = CallConfig()
        config.enable_chip_swimlane = requested_chip_level(request)
        config.output_prefix = str(tmp_path / "gather")
        worker.submit(
            worker.register(lambda orch, _args, _config: plan.launch(orch, handles, config), kind="orch")
        ).wait(timeout=2400)
        assert read(worker, target, "u1", (target.nbytes,)).tobytes() == expected
