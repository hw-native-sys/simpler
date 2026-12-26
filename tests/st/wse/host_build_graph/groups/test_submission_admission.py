# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A grouped Device submission is validated before any in-core GM marker can change."""

import contextlib
import json
import os
import tempfile
from array import array
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from simpler_setup import environment
from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(4)]


def run_probe(tmp_path, platform, physical, monkeypatch, invalid=None):
    directories = []
    create = tempfile.TemporaryDirectory

    def track(*args, **kwargs):
        value = create(*args, **kwargs)
        if kwargs.get("prefix") == "simpler-device-group-":
            directories.append(Path(value.name))
        return value

    monkeypatch.setattr(tempfile, "TemporaryDirectory", track)
    physical = sorted(physical)
    devices = [physical[i] for i in (3, 1, 0, 2)]
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=platform,
        runtime="host_build_graph",
    )
    entry = worker.register(
        build_callable(
            platform,
            Path(__file__).parent / "kernels",
            "admission_probe_orch.cpp",
            [D.INOUT, D.SCALAR, D.SCALAR, D.SCALAR],
            [("admission_probe.cpp", [D.INOUT, D.SCALAR])],
        )
    )
    spec = json.loads((environment.PROJECT_ROOT / "src/wse/platform/config/default_simulation.json").read_text())
    width = spec["hardware"]["devices_per_gm_domain"]
    domains = sorted({device // width for device in devices})
    try:
        worker.init()
        assert len(directories) == 1
        root = directories[0]

        def launch(orch, _args, _config):
            orch.submit_next_level_group(entry, bindings, config, workers=list(range(4)))

        launch_entry = worker.register(launch, kind="orch")
        for round_id in range(1 if invalid else 4):
            bindings, offsets = [], []
            for child, device in enumerate(devices):
                gm = worker.device_memory(worker_id=child).get_base_addr(memory="global")
                offset = 32768 + child * 64
                address = gm + offset
                sentinel = 0xA5000000 + child
                buffer = worker.create_buffer(4)
                try:
                    buffer.shm.buf[: buffer.nbytes] = array("I", [sentinel]).tobytes()
                    worker.copy_to(address, buffer)
                finally:
                    worker.release_buffer(buffer)
                page = os.sysconf("SC_PAGE_SIZE")
                stride = (gm.nbytes + page - 1) // page * page
                offsets.append((domains.index(device // width) * stride + offset, sentinel))
                args = TaskArgs()
                args.add_tensor(address.tensor(shapes=(1,), dtype=DataType.UINT32), TensorArgType.INOUT)
                # Every scheduler allocation exercises both submission kinds.
                args.add_scalar(int(child % 2 == 0))
                args.add_scalar(int(invalid is not None and child == 0))
                args.add_scalar(int(invalid == "orchestration"))
                bindings.append(args)
            config = CallConfig()
            config.enable_chip_swimlane = 2
            config.output_prefix = str(tmp_path / str(round_id))
            if invalid:
                with pytest.raises(RuntimeError):
                    worker.submit(launch_entry).wait(timeout=90)
            else:
                worker.submit(launch_entry).wait(timeout=90)
            with (root / "gm").open("rb") as backing:
                for offset, sentinel in offsets:
                    backing.seek(offset)
                    actual = array("I", backing.read(4))[0]
                    assert actual == (sentinel if invalid else 42)
            # A rejected submission can cancel peers before native admission.
            # Worker shutdown removes their shared admission storage.
            if invalid is None:
                assert not list(root.rglob("invocation-*"))
    finally:
        with contextlib.suppress(RuntimeError):
            worker.close()
    assert not root.exists()


@pytest.mark.parametrize(
    "failure_stage", [pytest.param("orchestration", marks=pytest.mark.manual(["wsesim"])), "placement"]
)
def test_invalid_peer_keeps_all_gm_markers_unchanged(tmp_path, st_platform, st_device_ids, monkeypatch, failure_stage):
    run_probe(tmp_path, st_platform, st_device_ids, monkeypatch, invalid=failure_stage)


def test_mixed_group_and_ordinary_ss_cleans_each_invocation(tmp_path, st_platform, st_device_ids, monkeypatch):
    run_probe(tmp_path, st_platform, st_device_ids, monkeypatch)
