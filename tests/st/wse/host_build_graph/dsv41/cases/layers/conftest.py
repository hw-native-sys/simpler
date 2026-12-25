# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Select and verify the explicit 30-Core test runtime at execution time."""

import json
import os
from pathlib import Path

import pytest


@pytest.fixture
def wse_layer_worker(st_device_ids, dsv41_profile):
    from simpler import WorkerSpec  # noqa: PLC0415
    from simpler.worker import Worker  # noqa: PLC0415

    from simpler_setup.runtime_builder import RuntimeBuilder  # noqa: PLC0415
    from tests.st.wse.build_profile import L25_CONFIG, digest  # noqa: PLC0415

    profile_path = Path(os.environ["DSV41_PROFILE"])
    profile = json.loads(profile_path.read_text())
    if profile["config_sha256"] != digest(L25_CONFIG):
        raise ValueError("configured 30-Core test profile differs from its recorded SHA256")
    hardware = profile["hardware"]
    if hardware["core_count"] != 30 or hardware["pe_per_core"] != 4 or hardware["devices_per_gm_domain"] != 4:
        raise ValueError("layer acceptance requires four Devices, thirty Cores each and four PEs per Core")
    for path, sha in profile["binaries"].items():
        if digest(path) != sha:
            raise ValueError("selected runtime binary differs from its recorded SHA256: " + path)
    previous = RuntimeBuilder._LIB_DIR
    worker = None
    try:
        RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
        worker = Worker(
            WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
            platform="wsesim",
            runtime="host_build_graph",
            transport="mailbox",
        )
        worker.init()
        for child in range(4):
            memory = worker.device_memory(worker_id=child)
            if memory.get_base_addr(coreid=29).nbytes <= 0:
                raise ValueError("Core29 has no application SRAM")
            try:
                memory.get_base_addr(coreid=30)
            except (ValueError, RuntimeError, IndexError):
                pass
            else:
                raise ValueError("selected runtime exposes Core30 instead of the test's 30-Core topology")
        yield worker
    finally:
        try:
            if worker is not None:
                worker.close()
        finally:
            RuntimeBuilder._LIB_DIR = previous
