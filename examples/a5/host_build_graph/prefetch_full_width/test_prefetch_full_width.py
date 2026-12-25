#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native SDMA prefetch on every A5 vector core."""

import ctypes
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, RunPreparationRefused, TaskArgs, TensorArgType

from simpler_setup.scene_test import compile_chip_callable_spec

HERE = Path(__file__).resolve().parent
LANES, WIDTH = 72, 16384
BASELINE, PREFETCH = range(2)
HBG, TMR = "host_build_graph", "tensormap_and_ringbuffer"
INPUT_DIR = HERE.parents[3] / "build" / "prefetch"
TIMING_SHAPES = ((64, 1), (8, 16))


def compile_demo(platform, runtime, *, cache_only):
    signature = [D.IN, D.INOUT, D.INOUT, D.SCALAR, D.SCALAR, D.SCALAR, D.SCALAR]
    spec = {
        "orchestration": {
            "source": str(HERE / "kernels/orchestration/prefetch_orch.cpp"),
            "function_name": "aicpu_orchestration_entry",
            "signature": signature,
        },
        "incores": [
            {
                "func_id": 0,
                "source": str(HERE / "kernels/aiv/kernel_prefetch_copy.cpp"),
                "core_type": "aiv",
                "signature": [*signature, D.SCALAR],
            }
        ],
    }
    return compile_chip_callable_spec(spec, platform, runtime, (__file__, platform, runtime), cache_only=cache_only)


def _input_path(frames, tiles):
    return INPUT_DIR / f"{frames}-{tiles}.npy"


def _source(frames, tiles):
    # Integer inputs and the reduction are exactly representable in FP32.
    source = np.empty((frames, LANES, tiles, WIDTH), dtype=np.float32)
    base = (np.arange(LANES * tiles * WIDTH, dtype=np.int32) % 251).reshape(LANES, tiles, WIDTH)
    for i in range(frames):
        source[i] = base + i
    return source


def _prepare(platform):
    for runtime in (HBG, TMR):
        compile_demo(platform, runtime, cache_only=False)
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(_input_path(1, 1), _source(1, 1))


def _prepare_timing(platform):
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    for frames, tiles in TIMING_SHAPES:
        np.save(_input_path(frames, tiles), _source(frames, tiles))


pytestmark = [
    pytest.mark.platforms(["a5"]),
    pytest.mark.device_count(1),
    pytest.mark.precompile(prepare=_prepare),
]


@contextmanager
def demo(platform, device, frames=1, tiles=1, runtime=HBG):
    chip = compile_demo(platform, runtime, cache_only=True)
    source = np.load(_input_path(frames, tiles), mmap_mode="c")
    worker = Worker(WorkerSpec(2, device_id=device), platform=platform, runtime=runtime)
    try:
        handle = worker.register(chip)
        worker.init()
        memory = worker.device_memory()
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
            start = perf_counter_ns()
            worker.run(handle, args)
            host_ns = perf_counter_ns() - start
            worker.copy_from(report, buffers[2])
            worker.copy_from(output, buffers[1])
            n = int(report[0, 0])
            assert 0 < n <= LANES, report[:, :3].tolist()
            assert np.all(report[:n, 0] == n) and np.all(report[n:] == -1)
            assert np.all(output[n:] == -1)
            np.testing.assert_array_equal(output[:n], source[frame, :n].sum(axis=1) + 8 * tiles)
            assert np.all(report[:n, 8:10] == n)
            np.testing.assert_array_equal(np.sort(report[:n, 1]), np.arange(n))
            if mode == PREFETCH:
                assert np.all(report[:n, 2] > 0)
                assert np.all(report[:n, 10] > 0) and np.unique(report[:n, 10]).size == n
                np.testing.assert_array_equal(report[:n, 11], report[:n, 1])
            return report[:n].copy(), host_ns

        try:
            yield run
        finally:
            for buffer in buffers:
                memory.free(buffer)
    finally:
        worker.close()


def _device_aiv_count(device):
    # Device quotas are independent of the Worker's stream and launch grid.
    get_limit = ctypes.CDLL("libascendcl.so").aclrtGetDeviceResLimit
    get_limit.argtypes = [ctypes.c_int32, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32)]
    cube, vector = ctypes.c_uint32(), ctypes.c_uint32()
    # aclrtDevResLimitType assigns 0 to Cube and 1 to Vector.
    assert get_limit(device, 0, ctypes.byref(cube)) == 0
    assert get_limit(device, 1, ctypes.byref(vector)) == 0
    return 2 * min(cube.value, vector.value // 2)


@pytest.mark.parametrize("runtime", [pytest.param(rt, marks=pytest.mark.runtime(rt)) for rt in (HBG, TMR)])
def test_prefetch(st_platform, st_device_ids, runtime):
    device = int(st_device_ids[0])
    with demo(st_platform, device, runtime=runtime) as run:
        previous = None
        for posts in (1, 65, 1):
            report, _ = run(PREFETCH, posts=posts)
            assert len(report) == _device_aiv_count(device)
            current = report[np.argsort(report[:, 1])]
            if previous is not None:
                np.testing.assert_array_equal(current[:, 10], previous[:, 10])
                np.testing.assert_array_equal(current[:, 2], previous[:, 2] + posts)
            print("SDMA prefetch", runtime, posts, current[:, [1, 2, 10]].tolist())
            previous = current


@pytest.mark.runtime(HBG)
@pytest.mark.manual(["a5"])
@pytest.mark.parametrize(
    ("posts", "frame"), [(0, 0), (1 << 31, 0), ((1 << 32) + 1, 0), (1, ((1 << 63) - 1) // (LANES * WIDTH))]
)
def test_rejected_run(st_platform, st_device_ids, posts, frame):
    device = int(st_device_ids[0])
    with demo(st_platform, device) as run:
        run(PREFETCH)
        with pytest.raises(RunPreparationRefused, match="code -5 "):
            run(PREFETCH, posts=posts, frame=frame)
    # A new Worker can acquire the same device after the failed run and close.
    with demo(st_platform, device) as run:
        run(PREFETCH)


@pytest.mark.runtime(HBG)
@pytest.mark.manual(["a5"])
@pytest.mark.platforms(["a5"])
@pytest.mark.precompile(prepare=_prepare_timing)
def test_prefetch_timing(st_platform, st_device_ids):
    # Each block reduces a contiguous span of 64 KiB tiles. Reverse both
    # the order and frame assignment so both arms see the same inputs.
    for frames, tiles in TIMING_SHAPES:
        with demo(st_platform, int(st_device_ids[0]), frames=frames, tiles=tiles) as run:
            run(BASELINE)
            run(PREFETCH)
            for pair in range(64):
                modes = (BASELINE, PREFETCH) if pair % 2 == 0 else (PREFETCH, BASELINE)
                for i, mode in enumerate(modes):
                    frame = (2 * pair + i + 1) % frames
                    if (pair // (frames // 2)) % 2:
                        frame = (frame + 2) % frames
                    report, host = run(mode, frame=frame)
                    print("Prefetch timing", tiles, pair, mode, host, report[:, 3:8].tolist())
