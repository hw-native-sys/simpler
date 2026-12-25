# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""L4 -> L3 -> sub re-export end-to-end (P1-B B3).

An L4-owned create_buffer backing reaches L3 as a Tensor; L3's orch forwards it re-exported to a
handle H' that keeps L4's canonical identity (no Tensor pass-through, no map on the forwarding hop),
to its sub; the sub (a compute leaf) maps H' and writes through it. The write lands in the shared
backing L4 owns.
No NPU device — L3 uses a SubWorker.
"""

import pytest
import torch
from simpler import Worker, WorkerSpec
from simpler.buffer import (
    AccessMode,
    AddressSpace,
    BackendKind,
    BufferDescriptor,
    CanonicalIdentity,
    TensorTransfer,
)
from simpler.task_interface import TaskArgs, TensorArgType

_F32 = 0  # DataType.FLOAT32 value


def _reexport_to_sub(orch, args, _config):
    assert args.scalar_count() == 2
    assert args.transfer(0) == (TensorTransfer.H2D if args.scalar(0) else TensorTransfer.NONE)
    task = TaskArgs()
    task.add_tensor(args.tensor(0), TensorArgType.INOUT, transfer=args.transfer(0))
    task.add_scalar(args.scalar(1))
    orch.submit_sub(args.handle(0), task)


@pytest.mark.parametrize("transfer", [TensorTransfer.NONE, TensorTransfer.H2D])
def test_l4_l3_reexport_carries_scalars(transfer):
    def increment(args):
        a = torch.frombuffer(args[0].buffer, dtype=torch.float32, count=4)
        a.add_(args.scalar(0))

    stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(WorkerSpec(4, children=[stage])) as root:
        sub = root.register(increment, kind="sub", level=2)
        entry = root.register(_reexport_to_sub, kind="orch", level=3)
        root.init()
        buffer = root.create_buffer(16)
        assert buffer.shm is not None
        tensor = torch.frombuffer(buffer.shm.buf, dtype=torch.float32, count=4)
        tensor.fill_(5)

        def dispatch(orch, _args, config):
            task = TaskArgs()
            task.add_tensor(buffer.tensor(shapes=(4,), dtype=_F32), TensorArgType.INOUT, transfer=transfer)
            task.add_scalar(int(transfer == TensorTransfer.H2D))
            task.add_scalar(7)
            task.add_handle(sub)
            orch.submit_next_level(entry, task, config, worker=0)

        try:
            root.run(root.register(dispatch, kind="orch"))
            assert tensor.tolist() == [12.0] * 4
        finally:
            del tensor


def test_reexport_preserves_canonical_identity():
    # Frozen model §5/§8: the canonical identity is invariant across every edge. Re-exporting a
    # forwarded upper-level backing keeps the SOURCE (owner_instance_id, owner_worker_path, buffer_id,
    # generation) — only the mapping is stripped (base=0, shm=None) on the forwarding hop. Dependency
    # inference keys on the identity, so an alias / retain-release must not split across L4→L3→L2.
    src_identity = CanonicalIdentity(b"\x9f" * 8, 42, 1)
    source = BufferDescriptor(
        identity=src_identity,
        address_space=AddressSpace.HOST,
        access=AccessMode.READWRITE,
        backend_kind=BackendKind.FORK_SHM,
        nbytes=1024,
        body=(0xDEAD0000).to_bytes(8, "little"),
    )
    w = Worker(WorkerSpec(3))
    h_prime = w._reexport(source)
    assert h_prime.identity == src_identity  # identity invariant across the edge
    assert h_prime.base == 0 and h_prime.shm is None  # no map on the forwarding hop
    assert h_prime.backend_kind == source.backend_kind and h_prime.body == source.body
    # A ref built over H' carries the same identity a downstream consumer keys deps on.
    assert h_prime.tensor((4,), _F32).buffer.identity == src_identity
