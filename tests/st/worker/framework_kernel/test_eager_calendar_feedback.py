# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A5 eager polling must release the run while its cold calendar sample is still being read."""

import ctypes
import logging
import os
import re
import runpy
import select
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

_EXAMPLE = Path(__file__).resolve().parents[4] / "examples/workers/l2/framework_kernel/main.py"

pytestmark = [
    pytest.mark.runtime_product("kernel"),
    pytest.mark.execution_mode("eager"),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.requires_hardware,
    pytest.mark.platforms(["a5"]),
    pytest.mark.test_environment("torch_npu"),
]


def _check_stored_plan(events, read_rc, text):
    kinds = [kind for kind, _, _ in events]
    if read_rc == 0 and "sample readback drain failed" not in text:
        assert kinds == ["MISS", "REUSE", "STORE", "HIT"], events
    else:
        assert f"sample readback failed: {read_rc}" in text or "sample readback drain failed" in text
        assert kinds.count("STORE") == 1 and kinds[-1] == "HIT", events
        assert "MISS" in kinds[2 : kinds.index("STORE")], events
    assert next(plan for kind, plan, _ in events if kind == "STORE") == events[-1][1]


def _check_diagnostic_plan(run, other, cache_events, key):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if any(e[0] == "STORE" and e[2] != key for e in cache_events()):
            break
        run(other)
        time.sleep(0.01)
    else:
        pytest.fail("diagnostic key never trained")
    run(other)
    seen = [e for e in cache_events() if e[2] != key]
    published = [e for e in seen if e[0] == "STORE"]
    assert len(published) == 1 and seen[-1] == ("HIT", *published[0][1:]), seen


def _check(device, output, mode):
    import torch  # noqa: PLC0415
    import torch_npu  # noqa: F401, PLC0415
    from simpler import WorkerSpec, task_interface  # noqa: PLC0415
    from simpler.worker import Worker  # noqa: PLC0415

    from simpler_setup.tools.dfx_output import single_execution_directory  # noqa: PLC0415
    from simpler_setup.tools.swimlane_converter import read_perf_data  # noqa: PLC0415

    example = runpy.run_path(str(_EXAMPLE))

    torch.npu.set_device(device)
    stream = torch.npu.Stream(device=device)
    worker = Worker(WorkerSpec(2, device_id=device), platform="a5", runtime="host_build_graph")
    logging.getLogger("simpler").setLevel(logging.INFO)
    logger = Path(task_interface._bind_host_log_session_directory()) / f"host.{os.getpid()}.log"
    entered, notify = os.pipe()
    gate, release = os.pipe()
    try:
        handle = worker.register(example["_compile"]("host_build_graph", "a5"))
        worker.init(borrowed_context_generation=1)
        with torch.npu.stream(stream):
            frames, _ = example["_prepare_frames"](torch, worker, handle, stream, stream.npu_stream, 1)
            frame = frames[0]
            a, b, result = frame["tensors"]
            a.fill_(2)
            b.fill_(3)

            def run(args=frame["args"], config=None):
                result.fill_(-1)
                ticket = worker.submit(handle, args, config, caller_stream=stream.npu_stream)
                stream.synchronize()
                assert ticket.done
                ticket.wait()
                actual = result.cpu()
                torch.testing.assert_close(actual, torch.full_like(actual, 5))

            def cache_events():
                assert task_interface._flush_host_log()
                return re.findall(
                    r"A5 calendar: (MISS|REUSE|HIT|STORE) plan=(\w+).*?kind=outer key=(\w+)", logger.read_text()
                )

            if mode in ("global-capture", "refused-read"):
                graph = torch.npu.NPUGraph()
                graph_output = torch.empty_like(a)
                torch.add(a, b, out=graph_output)
                stream.synchronize()
            ctypes.CDLL(None).gate_calendar_completion_read(notify, gate)
            run()
            assert select.select([entered], [], [], 5)[0], "cold sample was never read"
            assert os.read(entered, 1) == b"E"
            # The first sample is still on device. A second independent run must retire
            # without waiting for the read or overwriting the first run's storage.
            run()

            pending = cache_events()
            assert [kind for kind, _, _ in pending] == ["MISS", "REUSE"], pending
            key = pending[0][2]
            if mode == "diagnostic":
                other = example["_frame_args"](frame["buffers"], (1, *example["SHAPE"]))
                config = task_interface.CallConfig()
                config.enable_chip_swimlane = 2
                config.output_prefix = str(output.parent / "diagnostic")
                run(other, config)
                # DFX is delivered while the reader is blocked on the first sample.
                seen = [e for e in cache_events() if e[2] != key]
                assert [e[0] for e in seen] == ["MISS"], seen
                execution = single_execution_directory(output.parent / "diagnostic")
                data = read_perf_data(execution / "chip_swimlane_records.json")
                assert data["chip_swimlane_level"] == 2 and data["tasks"]

            def release_completion_read(token):
                os.write(release, token)
                assert select.select([entered], [], [], 5)[0], "background completion read did not finish"
                return struct.unpack("i", os.read(entered, struct.calcsize("i")))[0]

            if mode in ("eager", "diagnostic"):
                read_rc = release_completion_read(b"R")
                assert read_rc == 0
            else:
                with torch.npu.graph(graph, stream=stream, capture_error_mode="global"):
                    torch.add(a, b, out=graph_output)
                    read_rc = release_completion_read(b"F" if mode == "refused-read" else b"R")
                print(f"global capture completion read rc={read_rc}", flush=True)
                if mode == "refused-read":
                    assert read_rc == -7778
                a.fill_(4)
                graph.replay()
                actual = graph_output.cpu()
                torch.testing.assert_close(actual, torch.full_like(actual, 7))
                a.fill_(2)
            if read_rc != 0:
                assert all(e[0] != "STORE" for e in cache_events() if e[2] == key)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if any(e[0] == "STORE" and e[2] == key for e in cache_events()):
                    break
                if read_rc != 0 or (mode == "global-capture" and "sample readback drain failed" in logger.read_text()):
                    run()
                time.sleep(0.01)
            else:
                pytest.fail("cold sample was not stored after the second retirement")
            if mode == "diagnostic":
                _check_diagnostic_plan(run, other, cache_events, key)
            run()
            assert task_interface._flush_host_log()
            text = logger.read_text()
            output.write_text(text)
            events = [e for e in cache_events() if e[2] == key]
            _check_stored_plan(events, read_rc, text)
    finally:
        os.close(release)
        worker.close()
        for fd in (entered, notify, gate):
            os.close(fd)


@pytest.mark.parametrize("mode", ["eager", "global-capture", "refused-read", "diagnostic"])
def test_eager_calendar_feedback_releases_run_before_readback(tmp_path, request, mode):
    shim = tmp_path / "calendar_read_gate.so"
    subprocess.run(
        ["cc", "-shared", "-fPIC", str(Path(__file__).with_name("calendar_read_gate.c")), "-ldl", "-o", str(shim)],
        check=True,
    )
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), device, str(tmp_path / "calendar.log"), mode],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(sys.path),
            "LD_PRELOAD": os.pathsep.join(filter(None, (str(shim), os.environ.get("LD_PRELOAD")))),
            "TASK_QUEUE_ENABLE": "0",
        },
        check=True,
        timeout=120,
    )


if __name__ == "__main__":
    _check(int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
