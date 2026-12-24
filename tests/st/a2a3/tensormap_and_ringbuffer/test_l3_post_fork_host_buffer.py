#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""L3 Host buffers allocated after child startup (issue #1027 #1).

A raw parent virtual address cannot be dereferenced by an independent chip
process. Worker.create_buffer allocates a shared backing and Tensor arguments
carry descriptors that consumers resolve in their own address space.
The Linux Direct MPI path shares an FD with the chip rank; the mailbox
compatibility path uses POSIX shared memory. Both exercise the same in-place
Host input/output contract.
"""

import torch
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from simpler_setup import SceneTestCase, scene_test

KERNELS_BASE = "../../../../examples/a2a3/tensormap_and_ringbuffer/vector_example/kernels"

SIZE = 128 * 128
DTYPE = torch.float32
_F32 = DataType.FLOAT32


def _golden(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    s = a + b
    return (s + 1) * (s + 2) + s


def _one_task_orch(chip_handle, ba, bb, bout):
    def orch_fn(orch, _args, cfg):
        ta = TaskArgs()
        ta.add_tensor(ba.tensor((SIZE,), _F32), TensorArgType.INPUT)
        ta.add_tensor(bb.tensor((SIZE,), _F32), TensorArgType.INPUT)
        ta.add_tensor(bout.tensor((SIZE,), _F32), TensorArgType.OUTPUT_EXISTING)
        orch.submit_next_level(chip_handle, ta, cfg, worker=0)

    return orch_fn


@scene_test(level=3, runtime="tensormap_and_ringbuffer", mpi_platforms=("a2a3", "a2a3sim"))
class TestPostForkHostBufferZeroCopy(SceneTestCase):
    """Post-fork zero-copy host buffers on a single L3 worker (issue #1027 #1)."""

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
        {"name": "post_fork_zero_copy", "platforms": ["a2a3sim"]},
    ]

    def test_run(self, st_worker):
        """Same-host Host Buffers allocated after startup via ``create_buffer``.

        Fill the Buffers in place, run and read back without a per-run copy.
        The chip child is already started when the Buffers are created; naming
        each handle as a ``Tensor`` lets the child materialize its Host mapping.
        """
        worker = st_worker
        chip_handle = type(self)._st_chip_handles["vector"]

        nbytes = SIZE * DTYPE.itemsize  # element count × dtype size, not a magic 4
        ba = worker.create_buffer(nbytes)
        bb = worker.create_buffer(nbytes)
        bout = worker.create_buffer(nbytes)
        a = b = out = None
        result = False
        try:
            a = torch.frombuffer(ba.shm.buf, dtype=DTYPE, count=SIZE)
            b = torch.frombuffer(bb.shm.buf, dtype=DTYPE, count=SIZE)
            out = torch.frombuffer(bout.shm.buf, dtype=DTYPE, count=SIZE)
            a.fill_(5.0)  # in place → lands directly in the child-visible shm
            b.fill_(7.0)
            out.zero_()
            worker.run(
                worker.register(_one_task_orch(chip_handle, ba, bb, bout), kind="orch"), args=None, config=CallConfig()
            )
            result = torch.allclose(out, _golden(a, b), rtol=self.RTOL, atol=self.ATOL)
        finally:
            # Drop the views before freeing so the shm releases promptly, and do it
            # in finally so a run()/assert failure above still cleans up all three
            # buffers instead of leaving live views warning on the first free.
            del a, b, out
            ba.close()
            bb.close()
            bout.close()
        assert result


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
