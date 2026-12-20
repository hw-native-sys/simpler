#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""L3 create_buffer owner-side allocation (P1-B).

``Worker.create_buffer`` allocates a born-shared Buffer carrying a typed canonical identity.
There is **no eager export handshake**: the handle's self-describing descriptor rides embedded in
every Tensor built over it, and a consumer materializes it lazily on first receipt. This test
covers the owner-side contract — a live L3 Worker allocates handles that carry a stable identity, a
monotonic buffer_id, and usable born-shared backing, and releases them cleanly on close.

The Direct MPI worker allocates a shared FD slice. The vector callable gives the L3
worker a compute child (create_buffer requires a consumer).
"""

import sys

from _task_interface import OWNER_INSTANCE_ID_BYTES
from simpler.buffer import AddressSpace, BackendKind
from simpler.task_interface import ArgDirection as D

from simpler_setup import SceneTestCase, scene_test

KERNELS_BASE = "../../../../examples/a2a3/tensormap_and_ringbuffer/vector_example/kernels"


@scene_test(level=3, runtime="tensormap_and_ringbuffer", mpi_platforms=("a2a3", "a2a3sim"))
class TestL3CreateBuffer(SceneTestCase):
    """create_buffer owner-side allocation contract on a single L3 worker."""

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
                ],
            },
        ],
    }

    CASES = [
        {"name": "create_buffer_owner_contract", "platforms": ["a2a3sim"]},
    ]

    def test_run(self, st_worker):
        worker = st_worker

        h0 = worker.create_buffer(256)
        h1 = worker.create_buffer(512)

        # Owner-side handle contract.
        expected_backend = BackendKind.SHARED_FD_SLICE if sys.platform == "linux" else BackendKind.POSIX_SHM
        assert h0.backend_kind == expected_backend
        assert h0.address_space == AddressSpace.HOST
        assert len(h0.identity.owner_instance_id) == OWNER_INSTANCE_ID_BYTES
        assert h0.identity.owner_instance_id == h1.identity.owner_instance_id  # same incarnation
        assert h0.identity.buffer_id != h1.identity.buffer_id  # monotonic
        assert h0.identity.generation == 1
        assert h0.nbytes == 256 and h1.nbytes == 512

        # The backing is usable in place (born-shared shm).
        assert h0.shm is not None
        buf = h0.shm.buf
        assert buf is not None
        buf[:4] = b"\xde\xad\xbe\xef"
        assert bytes(buf[:4]) == b"\xde\xad\xbe\xef"

        # Worker close (framework-driven) releases both handles via _release_all_buffers.
