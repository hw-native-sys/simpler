#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Worker-local CCE SDMA prefetch, including queues above physical AIV 47."""

from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, RunPreparationRefused, RuntimeEnv, TaskArgs, TensorArgType
from simpler.worker import Worker

from simpler_setup.scene_test import compile_chip_callable_spec

HERE = Path(__file__).resolve().parent
LANES, WIDTH = 72, 16384
DISABLED, BASELINE, RECORDED, UNRECORDED = range(4)
pytestmark = [
    pytest.mark.platforms(["a5sim", "a5"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def compile_demo(platform):
    signature = [D.IN, D.INOUT, D.INOUT, D.SCALAR, D.SCALAR, D.SCALAR, D.SCALAR]
    spec = {
        "orchestration": {
            "source": str(HERE / "kernels/orchestration/prefetch_cmo_orch.cpp"),
            "function_name": "aicpu_orchestration_entry",
            "signature": signature,
        },
        "incores": [
            {
                "func_id": 0,
                "source": str(HERE / "kernels/aiv/kernel_prefetch_cmo_copy.cpp"),
                "core_type": "aiv",
                "signature": signature,
            }
        ],
    }
    return compile_chip_callable_spec(spec, platform, "host_build_graph", (__file__, platform))


@contextmanager
def demo(platform, device, enabled=True, frames=1, tiles=1):
    worker = Worker(level=2, platform=platform, runtime="host_build_graph", device_id=device)
    try:
        handle = worker.register(compile_demo(platform))
        worker.init(RuntimeEnv(sdma_cmo=True) if enabled else None)
        memory = worker.device_memory()
        # Keep all values exactly representable in FP32, including the reduction.
        source = np.empty((frames, LANES, tiles, WIDTH), dtype=np.float32)
        base = (np.arange(LANES * tiles * WIDTH, dtype=np.int32) % 251).reshape(LANES, tiles, WIDTH)
        for i in range(frames):
            source[i] = base + i
        output = np.empty((LANES, WIDTH), dtype=np.float32)
        report = np.empty((LANES, 16), dtype=np.int64)
        buffers = [memory.malloc(a.nbytes) for a in (source, output, report)]
        worker.copy_to(buffers[0], source)

        def run(mode, posts=1, frame=0):
            report.fill(-1)
            output.fill(-1)
            worker.copy_to(buffers[1], output)
            worker.copy_to(buffers[2], report)
            args = TaskArgs()
            args.add_tensor(buffers[0].tensor((source.size,), DataType.FLOAT32), TensorArgType.INPUT)
            args.add_tensor(buffers[1].tensor((output.size,), DataType.FLOAT32), TensorArgType.INOUT)
            args.add_tensor(buffers[2].tensor((report.size,), DataType.INT64), TensorArgType.INOUT)
            args.add_scalar(mode)
            args.add_scalar(posts)
            args.add_scalar(frame * LANES * tiles * WIDTH)
            args.add_scalar(tiles)
            config = CallConfig()
            # The wrap test uses one AIV. Regular runs use the full sync-start grid.
            config.outer_calendar_hash = int(posts > 1)
            start = perf_counter_ns()
            worker.run(handle, args, config)
            host_ns = perf_counter_ns() - start
            worker.copy_from(report, buffers[2])
            worker.copy_from(output, buffers[1])
            n = int(report[0, 0])
            assert 0 < n <= LANES, report[:, :3].tolist()
            assert np.all(report[:n, 0] == n) and np.all(report[n:] == -1)
            assert np.all(output[n:] == -1)
            np.testing.assert_array_equal(output[:n], source[frame, :n].sum(axis=1) + 8 * tiles)
            if mode >= RECORDED:
                assert np.all(report[:n, 2] > 0)
            if platform == "a5" and posts == 1:
                assert n > 48
                np.testing.assert_array_equal(np.sort(report[:n, 1]), np.arange(n))
            return report[:n].copy(), host_ns

        try:
            yield run
        finally:
            for buffer in buffers:
                memory.free(buffer)
    finally:
        worker.close()


def test_cmo(st_platform, st_device_ids):
    device = int(st_device_ids[0])
    with demo(st_platform, device, enabled=False) as run:
        run(DISABLED)
    with demo(st_platform, device) as run:
        first, _ = run(RECORDED)
        second, _ = run(RECORDED)
        if st_platform == "a5":
            first_ids = dict(first[:, 1:3].tolist())
            last_ids = dict(second[:, 1:3].tolist())
            assert set(first_ids) == set(last_ids)
            assert all(first_ids[lane] == 1 and last_ids[lane] == 2 for lane in first_ids)
            print("CMO physical AIV records", sorted((lane, first_ids[lane], last_ids[lane]) for lane in first_ids))
            for mode in (RECORDED, UNRECORDED):
                report, _ = run(mode, posts=2600)
                print("CMO wrap", mode, report[0, :8].tolist())
                assert report[0, 0] == 1
                lane, event = report[0, 1:3].tolist()
                # Five automatic markers plus the last explicitly recorded post.
                assert event - last_ids[lane] == (2600 if mode == RECORDED else 6)
                last_ids[lane] = event


@pytest.mark.manual(["a5"])
@pytest.mark.parametrize(
    ("posts", "frame"), [(0, 0), (1 << 31, 0), ((1 << 32) + 1, 0), (1, ((1 << 63) - 1) // (LANES * WIDTH))]
)
def test_rejected_run(st_platform, st_device_ids, posts, frame):
    device = int(st_device_ids[0])
    with demo(st_platform, device) as run:
        run(RECORDED)
        with pytest.raises(RunPreparationRefused, match="code -5 "):
            run(RECORDED, posts=posts, frame=frame)
    # A new Worker can acquire the same device after the failed run and close.
    with demo(st_platform, device) as run:
        run(RECORDED)


@pytest.mark.manual(["a5"])
@pytest.mark.platforms(["a5"])
def test_cmo_timing(st_platform, st_device_ids):
    # Each block reduces a contiguous span of 64 KiB tiles. Reverse both
    # the order and frame assignment so both arms see the same inputs.
    for tiles in (1, 16):
        frames = min(64, 128 // tiles)
        with demo(st_platform, int(st_device_ids[0]), frames=frames, tiles=tiles) as run:
            run(BASELINE)
            run(RECORDED)
            for pair in range(64):
                modes = (BASELINE, RECORDED) if pair % 2 == 0 else (RECORDED, BASELINE)
                for i, mode in enumerate(modes):
                    frame = (2 * pair + i + 1) % frames
                    if (pair // (frames // 2)) % 2:
                        frame = (frame + 2) % frames
                    report, host = run(mode, frame=frame)
                    print("CMO timing", tiles, pair, mode, host, report[:, 3:8].tolist())
