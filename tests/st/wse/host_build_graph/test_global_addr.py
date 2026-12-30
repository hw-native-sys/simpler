# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Global address metadata is available independently of Device control admission."""

from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import TaskArgs

from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


def test_global_address_query_during_live_group(st_platform, st_device_ids):
    directory = Path(__file__).parent / "direct_launch/kernels"
    spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=st_device_ids[0])])
    with Worker(spec, platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        memory = worker.device_memory(worker_id=0)
        window = memory.get_base_addr(coreid=0)
        chip = worker.register(build_callable(st_platform, directory, "empty_orch.cpp", [], []))

        def launch(orch, _args, config):
            orch.submit_next_level(chip, TaskArgs(), config, worker=0)
            assert memory.get_global_addr(coreid=0) == window.global_addr

        run = worker.submit(worker.register(launch, kind="orch"))
        assert memory.get_l2_addr(coreid=0) == window.l2_addr
        run.wait(timeout=30)
