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
and read the output. Direct MPI transmits task arguments to the chip rank, which maps the shared Host backing
and runs the kernel. The mailbox compatibility path resolves the named backing in its child.
The result lands in the shared output buffer with no per-run copy.
"""

import sys

import pytest
import torch
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, GroupTaskArgs, TaskArgs, TensorArgType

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


@scene_test(level=3, runtime="tensormap_and_ringbuffer", mpi_platforms=("a2a3", "a2a3sim"))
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
            worker.run(
                worker.register(_one_task_orch(chip_handle, a_ref, b_ref, out_ref), kind="orch"),
                args=None,
                config=CallConfig(),
            )
            result = torch.allclose(out, _golden(a, b), rtol=self.RTOL, atol=self.ATOL)
        finally:
            # Drop views before the framework-driven close unlinks the shm.
            a = b = out = None
        assert result, "Tensor-dispatched chip task did not produce the golden result"


_MPI_TARGET_ERROR = "Buffer reference is stale, targets another worker, or differs from its registration"


def _vector_snapshot(a, b, out, *, remote_device=False):
    args = TaskArgs()
    args.add_tensor(a.tensor((SIZE,), _F32), TensorArgType.INPUT)
    args.add_tensor(b.tensor((SIZE,), _F32), TensorArgType.INPUT)
    args.add_tensor(out.tensor((SIZE,), _F32), TensorArgType.OUTPUT_EXISTING)
    snapshot = args.snapshot_for_replay()
    if remote_device:
        # A remote device handle must be revalidated on each submission.
        assert snapshot is None
        return args
    assert isinstance(snapshot, TaskArgs)
    args.clear()
    return snapshot


@scene_test(level=3, runtime="tensormap_and_ringbuffer")
class TestL3ReplaySnapshot(SceneTestCase):
    """Replay a two-chip producer group and a consumer over the same bindings."""

    EXPECT_MPI = False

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
        mpi = self.EXPECT_MPI
        assert worker._mpi_direct_worker_ids == ([0, 1] if mpi else [])
        # Replay requires named Host storage. MPI's default shared FD is session-bound.
        allocate = worker._create_exportable_host_buffer if mpi else worker.create_buffer
        inputs = [allocate(nbytes) for _ in range(2)]
        partials = [allocate(nbytes) for _ in range(2)]
        output = allocate(nbytes)
        memories = [worker.device_memory(worker_id=rank) for rank in range(2)]
        addends = [memory.malloc(nbytes) for memory in memories]

        def view(buffer):
            return torch.frombuffer(buffer.shm.buf, dtype=DTYPE, count=SIZE)

        for rank in range(2):
            view(inputs[rank]).fill_(rank + 1)
            worker.copy_to(addends[rank], inputs[rank])
        group = [_vector_snapshot(inputs[i], addends[i], partials[i], remote_device=mpi) for i in range(2)]
        consumer = _vector_snapshot(partials[0], partials[1], output)

        def replay(orch, _args, cfg):
            orch.submit_next_level_group(vector, group, cfg, workers=[0, 1])
            # Only the tensor tags order this consumer after both producers.
            orch.submit_next_level(vector, consumer, cfg, worker=0)

        replay_entry = worker.register(replay, kind="orch")
        for step in range(2):
            expected = []
            for rank in range(2):
                view(inputs[rank]).fill_(2 * step + rank + 3)
                expected.append(_golden(view(inputs[rank]), torch.full((SIZE,), rank + 1, dtype=DTYPE)))
            worker.run(replay_entry)
            for rank in range(2):
                torch.testing.assert_close(view(partials[rank]), expected[rank])
            torch.testing.assert_close(view(output), _golden(*expected))

        def check_rejected(member, targets):
            def reject(orch, _args, cfg):
                reason = _MPI_TARGET_ERROR if mpi else f"not a live allocation on target worker {targets[member]}"
                with pytest.raises(ValueError, match=reason):
                    orch.submit_next_level(vector, group[member], cfg, worker=targets[member])
                with pytest.raises(ValueError, match=reason):
                    orch.submit_next_level_group(vector, group, cfg, workers=targets)

            worker.run(worker.register(reject, kind="orch"))

        check_rejected(0, [1, 0])  # Live allocation, wrong target.
        memories[1].free(addends[1])
        check_rejected(1, [0, 1])  # Correct targets, second allocation retired.
        memories[0].free(addends[0])


if sys.platform == "linux":

    @scene_test(level=3, runtime="tensormap_and_ringbuffer", mpi_platforms=("a2a3", "a2a3sim"))
    class TestL3MpiReplaySnapshot(TestL3ReplaySnapshot):
        """Direct MPI reuses device bindings and replays the Host consumer."""

        EXPECT_MPI = True


@scene_test(level=3, runtime="tensormap_and_ringbuffer", mpi_platforms=("a2a3", "a2a3sim"))
class TestL3GroupTemplate(SceneTestCase):
    """Exercise a permuted group with a reversed Host view and device shards."""

    CALLABLE = TestL3TensorDispatch.CALLABLE
    CASES = [{"name": "template", "platforms": ["a2a3sim", "a2a3"], "manual": ["a2a3"], "config": {"device_count": 2}}]

    def test_run(self, st_worker):
        worker = st_worker
        vector = type(self)._st_chip_handles["vector"]
        nbytes = SIZE * DTYPE.itemsize
        inputs = worker.create_buffer(2 * nbytes + 64)
        outputs = [worker.create_buffer(nbytes) for _ in range(2)]
        memories = [worker.device_memory(worker_id=worker_id) for worker_id in (1, 0)]
        addends = [memory.malloc(nbytes) for memory in memories]
        try:
            values = torch.frombuffer(inputs.shm.buf, dtype=DTYPE, count=2 * SIZE, offset=64).reshape(2, SIZE)
            result = [torch.frombuffer(out.shm.buf, dtype=DTYPE, count=SIZE) for out in outputs]
            for rank in range(2):
                result[rank].fill_(rank + 1)
                worker.copy_to(addends[rank], outputs[rank])
            template = GroupTaskArgs()
            template.add_tensor(
                inputs.tensor((2, SIZE), _F32, byte_offset=64),
                shape=(SIZE,),
                strides=(1,),
                offset_bytes=nbytes,
                rank_stride_bytes=-nbytes,
            )
            template.add_tensor(tuple(buf.tensor((SIZE,), _F32) for buf in addends), name="weights")
            template.add_tensor([buf.tensor((SIZE,), _F32) for buf in outputs], TensorArgType.OUTPUT_EXISTING)

            mpi = bool(worker._mpi_direct_worker_ids)

            def submit(orch, _args, cfg):
                reason = _MPI_TARGET_ERROR if mpi else "weights, logical rank 0: expected worker 0, actual worker 1"
                with pytest.raises(ValueError, match=reason):
                    orch.submit_next_level_group(vector, template, cfg, workers=[0, 1])
                orch.submit_next_level_group(vector, template, cfg, workers=[1, 0])

            submit_entry = worker.register(submit, kind="orch")
            for step in range(2):
                values[0].fill_(step + 2)
                values[1].fill_(step + 7)
                worker.run(submit_entry)
                torch.testing.assert_close(result[0], _golden(values[1], 1))
                torch.testing.assert_close(result[1], _golden(values[0], 2))
            memories[1].free(addends[1])
            addends.pop()

            def stale(orch, _args, cfg):
                reason = _MPI_TARGET_ERROR if mpi else "weights, logical rank 1: expected worker 0, stale"
                with pytest.raises(ValueError, match=reason):
                    orch.submit_next_level_group(vector, template, cfg, workers=[1, 0])

            worker.run(worker.register(stale, kind="orch"))
        finally:
            values = result = None
            for memory, addend in zip(memories, addends):
                memory.free(addend)


@scene_test(level=3, runtime="tensormap_and_ringbuffer")
class TestL3GroupTemplateMailbox(TestL3GroupTemplate):
    """Run the same bindings and golden on the local mailbox backend."""

    def test_group_reads_second_row_of_permuted_producer(self, st_worker):
        """Only the second producer row feeds the next group, in the opposite worker order."""
        vector = type(self)._st_chip_handles["vector"]
        nbytes = SIZE * DTYPE.itemsize
        inputs, partials, outputs = (st_worker.create_buffer(2 * nbytes) for _ in range(3))
        bias = st_worker.create_buffer(nbytes)
        torch.frombuffer(bias.shm.buf, dtype=DTYPE, count=SIZE).fill_(3)

        producer = GroupTaskArgs()
        producer.add_tensor(inputs.tensor((SIZE,), _F32), rank_stride_bytes=nbytes)
        producer.add_tensor(bias.tensor((SIZE,), _F32))
        producer.add_tensor(partials.tensor((SIZE,), _F32), TensorArgType.OUTPUT_EXISTING, rank_stride_bytes=nbytes)

        consumer = GroupTaskArgs()
        consumer.add_tensor(partials.tensor((SIZE,), _F32, byte_offset=nbytes))
        consumer.add_tensor(inputs.tensor((SIZE,), _F32), rank_stride_bytes=nbytes)
        consumer.add_tensor(outputs.tensor((SIZE,), _F32), TensorArgType.OUTPUT_EXISTING, rank_stride_bytes=nbytes)

        def submit(orch, _args, cfg):
            orch.submit_next_level_group(vector, producer, cfg, workers=[1, 0])
            orch.submit_next_level_group(vector, consumer, cfg, workers=[0, 1])

        entry = st_worker.register(submit, kind="orch")
        values = torch.frombuffer(inputs.shm.buf, dtype=DTYPE, count=2 * SIZE).reshape(2, SIZE)
        result = torch.frombuffer(outputs.shm.buf, dtype=DTYPE, count=2 * SIZE).reshape(2, SIZE)
        try:
            for step in range(2):
                values[0].fill_(step + 1)
                values[1].fill_(step + 5)
                st_worker.run(entry)
                torch.testing.assert_close(result, _golden(values, _golden(values[1], 3)))
        finally:
            values = result = None
