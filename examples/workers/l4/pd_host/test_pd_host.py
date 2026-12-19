# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Opt-in A3 multi-host Host PD run."""

import json
import os
import shutil
import uuid
from pathlib import Path

import pytest

from simpler_setup import SceneTestLevel, scene_level


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.platforms(["a2a3"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(1)
@pytest.mark.network1_remote_device_count(1)
def test_host_pd_a3(st_device_ids, st_network1_remote_device_ids, st_network1_logs, tmp_path):
    from examples.workers.l4.pd_host.main import main  # noqa: PLC0415 -- only Network1 runs the HIXL example

    config_path = os.environ.get("SIMPLER_PD_HOST_CONFIG")
    rank_python = os.environ.get("NETWORK1_MPI_PYTHON")
    mpirun = shutil.which("mpirun") or shutil.which("mpiexec")
    if not (config_path and rank_python and mpirun and os.environ.get("PYPTO_HIXL_BRIDGE")):
        pytest.skip("Host PD requires a prepared A3 two-host configuration and HIXL bridge")
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    assert [node["device"] for node in config["prefill"]] == list(st_device_ids)
    assert [node["device"] for node in config["decode"]] == list(st_network1_remote_device_ids)
    config.pop("request_socket", None)
    if "existing_kv_descriptors" in config:
        configured = Path(config["existing_kv_descriptors"])
        config["existing_kv_descriptors"] = str(configured.parent / f"{configured.name}-{uuid.uuid4().hex}")
    self_driving = tmp_path / "pd.json"
    self_driving.write_text(json.dumps(config), encoding="utf-8")
    assert main(["run", str(self_driving), "--python", rank_python]) == 0
