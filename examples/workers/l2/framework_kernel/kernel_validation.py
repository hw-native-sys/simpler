# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Observe a failed computation on the queued caller stream in an isolated process."""

import argparse
import json
import os
import re
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path


def _framework_error(error):
    # Secondary CANN diagnostics can contain an unrelated error code.
    primary = re.search(r"\berror code(?: is|:)\s*(\d+)\b", str(error))
    if primary is None:
        raise error
    print(error, file=sys.stderr, flush=True)
    return int(primary.group(1))


def _observe_event(event):
    # Torch's Event.synchronize uses the unbounded aclrtSynchronizeEvent API.
    # Query the original framework Event; the deadline only fails the test and
    # never supplies a last-use proof or permission to release its resources.
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        try:
            if event.query():
                return {"status": "complete"}
        except RuntimeError as error:
            return {"status": "error", "code": _framework_error(error)}
        os.sched_yield()
    return {"status": "not_ready"}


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


def run(runtime, device, module, mode="eager", *, platform="a2a3"):
    import torch  # noqa: PLC0415
    import torch_npu  # noqa: PLC0415, F401
    from main import _load_bridge  # noqa: PLC0415
    from simpler import WorkerSpec  # noqa: PLC0415
    from simpler.buffer import Buffer  # noqa: PLC0415
    from simpler.task_interface import DataType, TaskArgs, Tensor, TensorArgType  # noqa: PLC0415
    from simpler.worker import Worker  # noqa: PLC0415

    from simpler_setup.environment import PROJECT_ROOT  # noqa: PLC0415

    wheel = os.environ.get("FRAMEWORK_WHEEL_SITE")
    if wheel:
        assert PROJECT_ROOT.resolve() == (Path(wheel) / "simpler_setup" / "_assets").resolve()
    bridge = _load_bridge(module)
    torch.npu.set_device(device)
    stream = torch.npu.Stream(device=device)
    worker = Worker(WorkerSpec(2, device_id=device), platform=platform, runtime=runtime)
    compiled = _compile(runtime, platform, cache_only=bool(os.environ.get("SIMPLER_FRAMEWORK_BUILD_DIR")))
    assert os.environ["TASK_QUEUE_ENABLE"] == "1"
    handle = worker.register(compiled)
    worker.init(borrowed_context_generation=1)
    with torch.npu.stream(stream):
        raw_stream = stream.npu_stream
        tensors = tuple(torch.tensor([value], dtype=torch.int32, device="npu") for value in (1073741824, 77))
        args = TaskArgs()
        buffers = []
        for tensor, direction in zip(tensors, (TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING)):
            buffer = Buffer.wrap(
                address=tensor.data_ptr(), nbytes=tensor.element_size(), location=worker.device_location
            )
            args.add_tensor(Tensor(buffer, shapes=(1,), dtype=DataType.INT32), direction)
            buffers.append(buffer)

        graph = torch.npu.NPUGraph() if mode == "capture_replay" else None
        completion = torch.npu.Event()
        completion.record(stream)
        stream.synchronize()
        with torch.npu.graph(graph, stream=stream) if graph is not None else nullcontext():
            ticket = worker.prepare_submission(
                handle, args, caller_stream=raw_stream, keepalive=(stream, *buffers, *tensors)
            )
            if graph is not None:
                ticket._native_submission._register_model_destroy_notice()
            call = bridge.enqueue_native(ticket.native_handle, tensors)
        if graph is not None:
            call.check()
            stream.synchronize()
            actual = tensors[-1].cpu()
            torch.testing.assert_close(actual, torch.full_like(actual, 77), rtol=0, atol=0)
            graph.replay()

        completion.record(stream)
        event_result = _observe_event(completion)

        # Only the framework completion observers can supply the failure. A
        # callback error, failed recording or private Simpler wait cannot pass.
        try:
            stream.synchronize()
        except RuntimeError as error:
            call.check()
            code = _framework_error(error)
            assert code != 0
            assert not ticket.safe_to_release
            print(
                "KERNEL_VALIDATION_BOUNDARIES "
                + json.dumps(
                    {
                        "mode": mode,
                        "runtime": runtime,
                        "platform": platform,
                        "device": device,
                        "pid": os.getpid(),
                        "event": event_result,
                        "stream_code": code,
                        "callback_succeeded": True,
                        "resources_retained": not ticket.safe_to_release,
                        "stream_timeout_ms": int(os.environ.get("ACL_STREAM_TIMEOUT", "-1")),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            assert event_result["status"] == "error", event_result
            assert event_result["code"] != 0, event_result
            print(f"KERNEL_VALIDATION_STREAM {mode} {code}", flush=True)
            # No last-use proof on a failed stream. Keep the model, Worker
            # and all borrows live through process exit.
            os._exit(0)
        raise AssertionError("the framework stream accepted a failed kernel")


def main():
    from main import build_bridge  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("a2a3", "a5"), default="a2a3")
    parser.add_argument("--runtime", choices=("host_build_graph", "tensormap_and_ringbuffer"), required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--mode", choices=("eager", "capture_replay"), default="eager")
    bridge_source = parser.add_mutually_exclusive_group(required=True)
    bridge_source.add_argument("--bridge", type=Path)
    bridge_source.add_argument("--build-dir", type=Path)
    args = parser.parse_args()
    bridge = args.bridge if args.bridge is not None else build_bridge(args.build_dir)
    run(args.runtime, args.device, bridge, args.mode, platform=args.platform)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # The traceback retains failed-frame resources until process exit.
        # An unexpected observer result is no permission to destroy the model.
        traceback.print_exc()
        os._exit(1)
