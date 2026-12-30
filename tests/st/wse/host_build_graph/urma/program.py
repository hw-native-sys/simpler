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


def make_worker(devices):
    return Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform="wsesim",
        runtime="host_build_graph",
    )


def register_group(worker, entry, bindings, workers=None):
    def launch(orch, _args, config):
        members = list(range(len(bindings))) if workers is None else workers
        orch.submit_next_level_group(entry, bindings, config, workers=members)

    return worker.register(launch, kind="orch")


def read_words(worker, address, words):
    result = worker.create_buffer(words * 4)
    try:
        worker.copy_from(result, address)
        return np.frombuffer(bytes(result.host_view()), dtype=np.uint32)
    finally:
        worker.release_buffer(result)
