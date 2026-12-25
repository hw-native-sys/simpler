# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Group submission and host readback for URMA scenes."""

import numpy as np
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.shared_gm.test_gm_grants import read


def make_worker(devices):
    return Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform="wsesim",
        runtime="host_build_graph",
    )


def init_windows(worker, words, *, participants=None):
    """Give each chip a different registration offset in its own Batcher GM."""

    def window(mem, node):
        return mem.get_base_addr("batcher_gm") + 128 * (node.worker_id + 1)

    def setup(chip):
        if participants is None or chip.topology.worker_id in participants:
            chip.urma_register([window(chip.device_memory(), chip.topology)], words * 4)

    worker.init(wse_setup=setup)
    return [window(worker.device_memory(worker_id=node), node) for node in worker.topology.workers]


def register_group(worker, entry, bindings, workers=None):
    def launch(orch, _args, config):
        members = list(range(len(bindings))) if workers is None else workers
        orch.submit_next_level_group(entry, bindings, config, workers=members)

    return worker.register(launch, kind="orch")


def read_words(worker, address, words):
    return np.frombuffer(read(worker, address, words * 4), dtype=np.uint32)
