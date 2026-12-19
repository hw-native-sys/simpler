# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Observe a failed computation on the queued caller stream in an isolated process."""

import os
import re
import sys
from contextlib import nullcontext
from pathlib import Path


def _compile(runtime, platform, *, cache_only=False):
    from simpler.task_interface import ArgDirection as D  # noqa: PLC0415

    from simpler_setup.scene_test import compile_chip_callable_spec  # noqa: PLC0415

    kernels = Path(__file__).resolve().parent / "kernels"
    spec = {
        "orchestration": {
            "source": str(kernels / "validate_index_orch.cpp"),
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.IN, D.OUT],
        },
        "incores": [
            {
                "func_id": func,
                "source": str(kernels / "validate_index.cpp"),
                "core_type": "aiv",
                "signature": [D.IN, D.OUT],
            }
            for func in (219, 112)
        ],
    }
    return compile_chip_callable_spec(
        spec, platform, runtime, f"framework-validation-{platform}-{runtime}", cache_only=cache_only
    )


def run(platform, runtime, device, module, mode):
    import torch  # noqa: PLC0415
    import torch_npu  # noqa: PLC0415, F401
    from main import _default_call_config, _load_bridge  # noqa: PLC0415
    from simpler.buffer import Buffer  # noqa: PLC0415
    from simpler.task_interface import DataType, TaskArgs, Tensor, TensorArgType  # noqa: PLC0415
    from simpler.worker import Worker  # noqa: PLC0415

    from simpler_setup.environment import PROJECT_ROOT  # noqa: PLC0415

    wheel = os.environ.get("FRAMEWORK_WHEEL_SITE")
    if wheel:
        assert PROJECT_ROOT.resolve() == (Path(wheel) / "simpler_setup" / "_assets").resolve()
    compiled = _compile(runtime, platform, cache_only=bool(os.environ.get("SIMPLER_FRAMEWORK_BUILD_DIR")))
    assert os.environ["TASK_QUEUE_ENABLE"] == "1"
    bridge = _load_bridge(module)
    torch.npu.set_device(device)
    stream = torch.npu.Stream(device=device)
    worker = Worker(level=2, device_id=device, platform=platform, runtime=runtime)
    handle = worker.register(compiled)
    worker.init(borrowed_context_generation=1)
    config = _default_call_config()
    config.enable_dump_args = config.enable_chip_swimlane = config.enable_pmu = 0
    config.enable_scope_stats = config.enable_dep_gen = False
    with torch.npu.stream(stream):
        tensors = tuple(torch.tensor([value], dtype=torch.int32, device="npu") for value in (1073741824, 77))
        args = TaskArgs()
        buffers = []
        for tensor, direction in zip(tensors, (TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING), strict=True):
            buffer = Buffer.wrap(
                address=tensor.data_ptr(), nbytes=tensor.element_size(), location=worker.device_location
            )
            args.add_tensor(Tensor(buffer, shapes=(1,), dtype=DataType.INT32), direction)
            buffers.append(buffer)

        graph = torch.npu.NPUGraph() if mode == "capture_replay" else None
        raw_stream = stream.npu_stream
        stream.synchronize()
        with torch.npu.graph(graph, stream=stream) if graph is not None else nullcontext():
            ticket = worker.prepare_submission(
                handle, args, config, caller_stream=raw_stream, keepalive=(stream, *buffers, *tensors)
            )
            if graph is not None:
                ticket._native_submission._register_model_destroy_notice()
            call = bridge.enqueue_native(ticket.native_handle, tensors)
        if graph is not None:
            call.check()
            stream.synchronize()
            assert tensors[1].cpu().item() == 77
            graph.replay()

        # Only synchronization can supply the failure. A callback error, a
        # failed recording or a private Simpler wait must not satisfy the test.
        try:
            stream.synchronize()
        except RuntimeError as error:
            call.check()
            # Additional CANN diagnostics can mention a different, secondary code.
            primary = re.search(r"\berror code is (\d+)\b", str(error))
            if primary is None or int(primary.group(1)) != (507011 if graph is not None else 507018):
                raise
            print(error, file=sys.stderr, flush=True)
            assert not ticket.safe_to_release
            print(f"KERNEL_VALIDATION_STREAM {mode} {primary.group(1)}", flush=True)
            # No last-use proof on a failed stream. Keep the model, Worker
            # and all borrows live through process exit.
            os._exit(0)
        raise AssertionError("the framework stream accepted a failed kernel")


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]), sys.argv[5])
