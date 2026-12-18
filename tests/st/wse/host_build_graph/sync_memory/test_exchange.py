# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run a same-Core or cross-Core producer/consumer exchange through ordinary sync SRAM operands."""

import json
from array import array
from pathlib import Path

import pytest
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


def run_case(output, *, remote=False, early=False, repeat=False, platform="wsesim", device=0, chip_level=3):
    output.mkdir(parents=True, exist_ok=True)
    consumer = 6 if remote else 2
    kernel = build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "orchestration.cpp",
        [D.INOUT] * 2 + [D.IN] * 3,
        [("exchange.cpp", [D.INOUT] * 2 + [D.IN] * 2)],
    )
    worker = Worker(
        WorkerSpec(2, device_id=device),
        platform=platform,
        runtime="host_build_graph",
    )
    worker.init()
    try:
        args = TaskArgs()
        memory = worker.device_memory()
        data = memory.get_base_addr(coreid=2)
        result = memory.get_base_addr(coreid=consumer) + 64
        for location in (data, result):
            args.add_tensor(location.tensor(shapes=(1,), dtype=DataType.UINT32), TensorArgType.INOUT)
        args.add_scalar(int(remote))
        args.add_scalar(int(early))
        args.add_scalar(int(repeat))
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(output)
        worker.run(worker.register(kernel), args, config)
        actual = array("I", [100])
        worker.copy_from(actual, result)
        assert actual[0] == (0 if early else 42)
    finally:
        worker.close()
    calendar = json.loads((output / "calendar.json").read_text())
    assert calendar["waits"] == [[]]
    data_range = {"memory": "local", "core_id": 2, "offset": 0, "bytes": 4}
    protocol = {
        "name": "X ready",
        "offset": 0,
        "bytes": 4,
        "target": 1,
        "producer": {"core_id": 2, "pe_id": 2},
        "consumer": {"core_id": consumer, "pe_id": 3},
        "data": data_range,
    }
    annotations = {
        "regions": [{"name": "X", "kind": "activation", **data_range}],
        "sync_protocols": [protocol],
    }
    (output / "memory_annotations.json").write_text(json.dumps(annotations))


@pytest.mark.manual(["wsesim"])
@pytest.mark.parametrize(("remote", "early"), [(False, False), (False, True), (True, False)])
def test_exchange(tmp_path, st_platform, st_device_ids, remote, early, request):
    run_case(
        tmp_path,
        remote=remote,
        early=early,
        platform=st_platform,
        device=st_device_ids[0],
        chip_level=request.config.getoption("--enable-chip-swimlane") or 0,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--remote", action="store_true")
    parser.add_argument("--early", action="store_true")
    parser.add_argument("--repeat-publish", action="store_true")
    options = parser.parse_args()
    run_case(options.output, remote=options.remote, early=options.early, repeat=options.repeat_publish)
