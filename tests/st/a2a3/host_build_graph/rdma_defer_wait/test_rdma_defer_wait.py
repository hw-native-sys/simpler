# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Two local Direct MPI ranks exchange HBM slices and consume a deferred GET in HBG."""

from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CommBufferSpec, DataType, TaskArgs, TensorArgType

from simpler_setup import SceneTestLevel, scene_level
from simpler_setup.scene_test import compile_chip_callable_spec, l3_compile_cache_key

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[4]
_EXAMPLES = _ROOT / "examples/a2a3/tensormap_and_ringbuffer"
_INPUTS = _ROOT / "build/rdma_defer_wait/inputs.npy"
_RUNTIME = "host_build_graph"
# The shared consumer kernel processes two 64 x 128 float tiles.
_COUNT = 128 * 128
_GUARD_BYTES = 64
_GUARD = _GUARD_BYTES // np.dtype(np.float32).itemsize
_PAYLOAD = slice(_GUARD, _GUARD + _COUNT)
_SLOT_COUNT = _COUNT + 2 * _GUARD
_SLOT_BYTES = _SLOT_COUNT * np.dtype(np.float32).itemsize
_SLOTS = ("put_src", "put_dst", "get_src", "get_dst", "result")


def _chip(platform, *, cache_only):
    spec = {
        "orchestration": {
            "source": str(_HERE / "kernels/orchestration/rdma.cpp"),
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.IN, D.IN, D.IN, D.INOUT, D.OUT, D.SCALAR, D.SCALAR, D.SCALAR],
        },
        "incores": [
            {
                "func_id": 0,
                "source": str(_EXAMPLES / "rdma_async_completion_demo/kernels/aiv/rdma_transfer.cpp"),
                "core_type": "aiv",
                "signature": [D.IN, D.IN, D.IN, D.OUT, D.SCALAR, D.SCALAR, D.SCALAR],
            },
            {
                "func_id": 1,
                "source": str(_EXAMPLES / "sdma_async_completion_demo/kernels/aiv/kernel_consumer.cpp"),
                "core_type": "aiv",
                "signature": [D.IN, D.OUT],
            },
        ],
    }
    key = l3_compile_cache_key(__name__, "test_mpi_rdma_defer_wait", "transfer", platform, _RUNTIME)
    return compile_chip_callable_spec(spec, platform, _RUNTIME, key, cache_only=cache_only)


def _prepare(platform):
    _chip(platform, cache_only=False)
    _INPUTS.parent.mkdir(parents=True, exist_ok=True)
    # Distinct negative values expose overwrites even between adjacent guards.
    shape = (2, 2, len(_SLOTS), _SLOT_COUNT)
    inputs = -np.arange(1, np.prod(shape) + 1, dtype=np.float32).reshape(shape)
    sources = np.arange(1, 8 * _COUNT + 1, dtype=np.float32).reshape(2, 2, 2, _COUNT)
    inputs[:, :, 0, _PAYLOAD] = sources[:, :, 0]
    inputs[:, :, 2, _PAYLOAD] = sources[:, :, 1]
    np.save(_INPUTS, inputs)


@scene_level(SceneTestLevel.NODE)
@pytest.mark.platforms(["a2a3"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
@pytest.mark.manual(["a2a3"])
@pytest.mark.precompile(prepare=_prepare)
def test_mpi_rdma_defer_wait(st_platform, st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
    inputs = np.load(_INPUTS)
    chips = [WorkerSpec(2, worker_id=key, device_id=dev) for key, dev in zip((7, 25), st_device_ids[:2])]
    members = [25, 7]
    domains = []
    with Worker(WorkerSpec(3, children=chips), transport="mpi", platform=st_platform, runtime=_RUNTIME) as worker:
        transfer = worker.register(_chip(st_platform, cache_only=True))
        worker.init()

        def exchange(orch, _args, cfg):
            step = len(domains)
            domain = orch.get_or_allocate_domain(
                name="rdma",
                members=members,
                workspace_engines=("rdma",),
                window_size=_SLOT_BYTES * len(_SLOTS),
                buffers=[CommBufferSpec(name, "float32", _SLOT_COUNT, _SLOT_BYTES) for name in _SLOTS],
                retain_after_run=True,
            )
            domains.append(domain)
            tasks = []
            for rank in range(2):
                args = TaskArgs()
                access_modes = [TensorArgType.INPUT] * 3 + [TensorArgType.INOUT, TensorArgType.OUTPUT_EXISTING]
                for slot, values, access in zip(_SLOTS, inputs[step, rank], access_modes):
                    orch.copy_to_domain(domain, rank, values.tobytes(), buffer=slot)
                    buffer = domain.member(rank).buffers[slot]
                    args.add_tensor(buffer.tensor((_COUNT,), DataType.FLOAT32, byte_offset=_GUARD_BYTES), access)
                args.add_domain_context(domain, rank)
                args.add_scalar(1 - rank)
                args.add_scalar(step)  # Build a session per request, then reuse one for PUT and GET.
                tasks.append(args)
            orch.submit_next_level_group(transfer, tasks, cfg, workers=members)

        entry = worker.register(exchange, kind="orch")
        with closing(worker.create_buffer(_SLOT_BYTES)) as scratch:
            for step in range(2):
                worker.run(entry)
                assert domains[-1] is domains[0]
                for rank in range(2):
                    peer = inputs[step, 1 - rank]
                    expected = dict(zip(_SLOTS, inputs[step, rank].copy()))
                    expected["put_dst"][_PAYLOAD] = peer[0, _PAYLOAD]
                    expected["get_dst"][_PAYLOAD] = peer[2, _PAYLOAD]
                    expected["result"][_PAYLOAD] = peer[2, _PAYLOAD] + 1
                    for slot, values in expected.items():
                        worker.copy_from(scratch, domains[0].member(rank).buffers[slot])
                        with scratch.host_view() as raw:
                            np.testing.assert_array_equal(
                                np.frombuffer(raw, dtype=np.float32), values, err_msg=f"{step=} {rank=} {slot=}"
                            )
        domains[0].release()
        assert domains[0].freed and not worker.live_domains
