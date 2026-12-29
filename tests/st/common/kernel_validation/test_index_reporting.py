# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A bad input must fail the run without delivering a dependent output."""

import re

import pytest
import torch
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig
from simpler.worker import Worker

from examples.workers.l2.framework_kernel.kernel_validation import _compile as compile_index_case
from simpler_setup import TaskArgsBuilder, TensorArg
from simpler_setup.log_config import configure_logging
from simpler_setup.scene_test import _build_l2_ref_args

pytestmark = [
    pytest.mark.device_count(1),
    pytest.mark.timeout(180),
    pytest.mark.usefixtures("st_fault_timeouts"),
]


@pytest.mark.parametrize(
    "runtime",
    [
        pytest.param(
            "tensormap_and_ringbuffer",
            marks=[pytest.mark.platforms(["a2a3", "a2a3sim"]), pytest.mark.runtime("tensormap_and_ringbuffer")],
        ),
        pytest.param(
            "host_build_graph",
            marks=[pytest.mark.platforms(["a5", "a5sim"]), pytest.mark.runtime("host_build_graph")],
        ),
    ],
)
@pytest.mark.parametrize(
    "index", [-1, 129279, 129280, pytest.param(1073741824, marks=pytest.mark.manual(["a2a3", "a5"]))]
)
def test_input_index_reaches_host(st_platform, st_device_ids, capfd, index, runtime):
    configure_logging("error")
    call = compile_index_case(runtime, st_platform)
    worker = Worker(WorkerSpec(2, device_id=int(st_device_ids[0])), platform=st_platform, runtime=runtime)
    try:
        handle = worker.register(call)
        args = TaskArgsBuilder(
            TensorArg("index", torch.tensor([index], dtype=torch.int32)),
            TensorArg("output", torch.tensor([77], dtype=torch.int32)),
        )
        task_args, _keepalive = _build_l2_ref_args(args, [D.IN, D.OUT], worker)
        worker.init()
        config = CallConfig()
        config.enable_dump_args = config.enable_chip_swimlane = config.enable_pmu = 0
        config.enable_scope_stats = config.enable_dep_gen = False
        if 0 <= index < 129280:
            worker.run(handle, task_args, config)
            assert args.output.item() == index
            return
        with pytest.raises(RuntimeError):
            worker.run(handle, task_args, config)
    finally:
        worker.close()
    # The failure can reach the caller before the host finishes logging the diagnostic.
    out, err = capfd.readouterr()
    code = 200302 if st_platform.startswith("a2a3") else 106
    pattern = (
        rf"Kernel validation: code={code} task=0x[0-9a-f]+ func=219 block=0 arg=0 "
        rf"value={index} range=\[0,129280\)"
    )
    match = re.search(pattern, out + err)
    assert match, out + err
    print(match.group())
