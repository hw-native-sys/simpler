#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""L3->L2 chip dispatch over the Tensor wire (P1-B B3, minimal end-to-end).

The L3 orch is a pure DAG builder over views: it names task args as Tensors built from handles
(create_buffer + handle.ref), never touching data. torch is used only OUTSIDE run() to fill inputs
and read the output. The owner writes a Tensor blob to the chip mailbox; the chip child materializes
it back to Tensors (read_args_from_blob -> ImportRegistry -> materialize_task_args) and runs the
kernel; the result lands in the shared output buffer with no per-run copy.
"""

import pytest
import torch
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, TaskArgs, TensorArgType

from simpler_setup import SceneTestCase, scene_test

KERNELS_BASE = "../../../../examples/a2a3/tensormap_and_ringbuffer/vector_example/kernels"

SIZE = 128 * 128
DTYPE = torch.float32
_F32 = 0  # DataType.FLOAT32 value


def _golden(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    s = a + b
    return (s + 1) * (s + 2) + s


def _one_task_orch(chip_handle, a_ref, b_ref, out_ref):
    def orch_fn(orch, _args, cfg):
        ta = TaskArgs()
        ta.add_tensor(a_ref, TensorArgType.INPUT)
        ta.add_tensor(b_ref, TensorArgType.INPUT)
        ta.add_tensor(out_ref, TensorArgType.OUTPUT_EXISTING)
        orch.submit_next_level(chip_handle, ta, cfg, worker=0)

    return orch_fn


@scene_test(level=3, runtime="tensormap_and_ringbuffer")
class TestL3TensorDispatch(SceneTestCase):
    """A single chip task dispatched over the Tensor wire on one L3 worker."""

    CALLABLE = {
        "callables": [
            {
                "name": "vector",
                "orchestration": {
                    "source": f"{KERNELS_BASE}/orchestration/example_orchestration.cpp",
                    "function_name": "aicpu_orchestration_entry",
                    "signature": [D.IN, D.IN, D.OUT],
                },
                "incores": [
                    {
                        "func_id": 0,
                        "source": f"{KERNELS_BASE}/aiv/kernel_add.cpp",
                        "core_type": "aiv",
                        "signature": [D.IN, D.IN, D.OUT],
                    },
                    {
                        "func_id": 1,
                        "source": f"{KERNELS_BASE}/aiv/kernel_add_scalar.cpp",
                        "core_type": "aiv",
                        "signature": [D.IN, D.OUT],
                    },
                    {
                        "func_id": 2,
                        "source": f"{KERNELS_BASE}/aiv/kernel_mul.cpp",
                        "core_type": "aiv",
                        "signature": [D.IN, D.IN, D.OUT],
                    },
                ],
            },
        ],
    }

    CASES = [
        {"name": "tensor_dispatch", "manual": ["a2a3"], "platforms": ["a2a3sim", "a2a3"]},
    ]

    def test_run(self, st_worker):
        worker = st_worker
        chip_handle = type(self)._st_chip_handles["vector"]

        nbytes = SIZE * DTYPE.itemsize
        a_h = worker.create_buffer(nbytes)
        b_h = worker.create_buffer(nbytes)
        out_h = worker.create_buffer(nbytes)
        a = b = out = None
        result = False
        try:
            # torch is used only outside run(): fill inputs before, read output after.
            a = torch.frombuffer(a_h.shm.buf, dtype=DTYPE, count=SIZE)
            b = torch.frombuffer(b_h.shm.buf, dtype=DTYPE, count=SIZE)
            out = torch.frombuffer(out_h.shm.buf, dtype=DTYPE, count=SIZE)
            a.fill_(5.0)
            b.fill_(7.0)
            out.zero_()
            # The orch names args purely as Tensor views built from the handles.
            a_ref = a_h.tensor(shapes=(SIZE,), dtype=_F32)
            b_ref = b_h.tensor(shapes=(SIZE,), dtype=_F32)
            out_ref = out_h.tensor(shapes=(SIZE,), dtype=_F32)
            worker.run(_one_task_orch(chip_handle, a_ref, b_ref, out_ref), args=None, config=CallConfig())
            result = torch.allclose(out, _golden(a, b), rtol=self.RTOL, atol=self.ATOL)
        finally:
            # Drop views before the framework-driven close unlinks the shm.
            a = b = out = None
        assert result, "Tensor-dispatched chip task did not produce the golden result"


def _vector_snapshot(a, b, out):
    args = TaskArgs()
    args.add_tensor(a.tensor((SIZE,), _F32), TensorArgType.INPUT)
    args.add_tensor(b.tensor((SIZE,), _F32), TensorArgType.INPUT)
    args.add_tensor(out.tensor((SIZE,), _F32), TensorArgType.OUTPUT_EXISTING)
    snapshot = args.snapshot_for_replay()
    assert isinstance(snapshot, TaskArgs)
    args.clear()
    return snapshot


@scene_test(level=3, runtime="tensormap_and_ringbuffer")
class TestL3ReplaySnapshot(SceneTestCase):
    """Replay a two-chip producer group and a consumer over the same bindings."""

    CALLABLE = TestL3TensorDispatch.CALLABLE
    CASES = [
        {
            "name": "replay",
            "manual": ["a2a3"],
            "platforms": ["a2a3sim", "a2a3"],
            "config": {"device_count": 2},
        },
    ]

    def test_run(self, st_worker):
        worker = st_worker
        vector = type(self)._st_chip_handles["vector"]
        nbytes = SIZE * DTYPE.itemsize
        inputs = [worker.create_buffer(nbytes) for _ in range(2)]
        partials = [worker.create_buffer(nbytes) for _ in range(2)]
        output = worker.create_buffer(nbytes)
        memories = [worker.device_memory(worker_id=rank) for rank in range(2)]
        addends = [memory.malloc(nbytes) for memory in memories]

        def view(buffer):
            return torch.frombuffer(buffer.shm.buf, dtype=DTYPE, count=SIZE)

        for rank in range(2):
            view(inputs[rank]).fill_(rank + 1)
            worker.copy_to(addends[rank], inputs[rank])
        group = [_vector_snapshot(inputs[i], addends[i], partials[i]) for i in range(2)]
        consumer = _vector_snapshot(partials[0], partials[1], output)

        def replay(orch, _args, cfg):
            orch.submit_next_level_group(vector, group, cfg, workers=[0, 1])
            # Only the tensor tags order this consumer after both producers.
            orch.submit_next_level(vector, consumer, cfg, worker=0)

        for step in range(2):
            expected = []
            for rank in range(2):
                view(inputs[rank]).fill_(2 * step + rank + 3)
                expected.append(_golden(view(inputs[rank]), torch.full((SIZE,), rank + 1, dtype=DTYPE)))
            worker.run(replay)
            for rank in range(2):
                torch.testing.assert_close(view(partials[rank]), expected[rank])
            torch.testing.assert_close(view(output), _golden(*expected))

        def check_rejected(member, targets):
            def reject(orch, _args, cfg):
                reason = f"not a live allocation on target worker {targets[member]}"
                with pytest.raises(ValueError, match=reason):
                    orch.submit_next_level(vector, group[member], cfg, worker=targets[member])
                with pytest.raises(ValueError, match=reason):
                    orch.submit_next_level_group(vector, group, cfg, workers=targets)

            worker.run(reject)

        check_rejected(0, [1, 0])  # Live allocation, wrong target.
        memories[1].free(addends[1])
        check_rejected(1, [0, 1])  # Correct targets, second allocation retired.
        memories[0].free(addends[0])


@scene_test(level=3, runtime="tensormap_and_ringbuffer")
class TestL3PreparedChipGroup(SceneTestCase):
    CALLABLE = TestL3TensorDispatch.CALLABLE
    CASES = [{"name": "prepared", "platforms": ["a2a3sim"], "config": {"device_count": 2}}]

    def test_run(self, st_worker):
        worker = st_worker
        vector = type(self)._st_chip_handles["vector"]
        nbytes = SIZE * DTYPE.itemsize
        memories = [worker.device_memory(worker_id=rank) for rank in range(2)]
        allocations = [[memory.malloc(nbytes) for _ in range(3)] for memory in memories]
        inputs = [worker.create_buffer(nbytes) for _ in range(2)]
        output = worker.create_buffer(nbytes)
        group = [_vector_snapshot(*rank_allocations) for rank_allocations in allocations]
        captured = []

        def capture(orch, _args, cfg):
            _, binding = orch._capture_chip_group(vector, group, cfg, [0, 1])
            assert binding is not None
            captured.append(binding)

        def replay(orch, _args, cfg):
            assert orch._try_submit_prepared_chip_group(captured[0], cfg)

        def view(buffer):
            return torch.frombuffer(buffer.shm.buf, dtype=DTYPE, count=SIZE)

        for step in range(3):
            for rank, (first, second, _) in enumerate(allocations):
                view(inputs[rank]).fill_(step + rank)
                worker.copy_to(first, inputs[rank])
                worker.copy_to(second, inputs[rank])
            worker.run(capture if step == 0 else replay)
            for rank, (_, _, result) in enumerate(allocations):
                worker.copy_from(output, result)
                expected = torch.full((SIZE,), step + rank, dtype=DTYPE)
                torch.testing.assert_close(view(output), _golden(expected, expected), rtol=0, atol=0)

        memories[1].free(allocations[1].pop())

        def stale(orch, _args, cfg):
            assert not orch._try_submit_prepared_chip_group(captured[0], cfg)

        worker.run(stale)
        for memory, rank_allocations in zip(memories, allocations, strict=True):
            for allocation in rank_allocations:
                memory.free(allocation)
