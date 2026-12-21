# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Stage the A3 two-rank PUT/GET scene before acquiring the device pair."""

import os
import sys
from pathlib import Path

import torch
from simpler.worker import Worker

from examples.a2a3.tensormap_and_ringbuffer.rdma_async_completion_demo.test_rdma_async_completion_demo import (
    TestRdmaAsyncCompletionDemo as Demo,
)
from simpler_setup import TaskArgsBuilder, TensorArg
from simpler_setup.scene_test import compile_chip_callable_spec, l3_compile_cache_key

CASE = next(case for case in Demo.CASES if case["name"] == "put_get_256b")
DATA = Path("build/ci-rdma/put_get.pt")


def load_prepared_callable():
    runtime = Demo._st_runtime
    (spec,) = Demo.CALLABLE["callables"]
    key = l3_compile_cache_key(Demo.__module__, Demo.__qualname__, spec["name"], "a2a3", runtime)
    chip = compile_chip_callable_spec(spec, "a2a3", runtime, key, cache_only=True)
    return spec["name"], chip


def prepare():
    demo = Demo()
    demo.build_callable("a2a3")
    load_prepared_callable()
    params = CASE["params"]
    inputs = demo.generate_args(params)
    expected = inputs.clone()
    demo.compute_golden(expected, params)
    torch.save([{name: getattr(args, name) for name in args.tensor_names()} for args in (inputs, expected)], DATA)


class PreparedDemo(Demo):
    """Reuse the scene's orchestration, destination readback and exact comparison."""

    def __init__(self):
        self.inputs, self.expected = torch.load(DATA, weights_only=True)
        self.checked = False

    def generate_args(self, params):
        args = TaskArgsBuilder(*(TensorArg(name, value) for name, value in self.inputs.items()))
        args.add_scalar("reuse_session", int(params["reuse_session"]))
        return args

    def compute_golden(self, args, params):
        for name, value in self.expected.items():
            getattr(args, name).copy_(value)

    def compare_outputs(self, actual, golden, output_names, params):
        super().compare_outputs(actual, golden, output_names, params)
        self.checked = True


def device():
    devices = [int(device_id) for device_id in os.environ["TASK_DEVICE"].split(",")]
    if len(devices) != 2 or devices[0] == devices[1]:
        raise ValueError("Expected two distinct A3 devices")
    demo = PreparedDemo()
    name, chip = load_prepared_callable()
    worker = Worker(
        level=3,
        device_ids=devices,
        l2_transport="mailbox",
        num_sub_workers=0,
        platform="a2a3",
        runtime=Demo._st_runtime,
    )
    try:
        handles = {name: worker.register(chip)}
        worker.init()
        demo._run_and_validate(worker, handles, CASE)
    finally:
        worker.close()
    if not demo.checked:
        raise RuntimeError("RDMA PUT/GET did not compare both ranks")
    print("PASS put_get_256b")


if __name__ == "__main__":
    {"prepare": prepare, "device": device}[sys.argv[1]]()
