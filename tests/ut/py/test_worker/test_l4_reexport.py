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

import struct

from simpler.buffer import (
    AccessMode,
    AddressSpace,
    BackendKind,
    BufferDescriptor,
    CanonicalIdentity,
    TensorTransfer,
)
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.remote_l3_session import get_inner_handle
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from ._mpi_app import inner_sub_callable, run_mpi_app

_F32 = 0  # DataType.FLOAT32 value


def _write(args):
    assert args.scalar_count() == 2
    struct.pack_into("<ff", args[0].buffer, 0, float(args.scalar(0)), float(args.scalar(1)))


def reexport_application():
    root = Worker.current()
    backing = root.create_buffer(24)
    try:
        with inner_sub_callable(root, _write) as digest:
            identity = (backing.identity.owner_instance_id, backing.identity.buffer_id, backing.identity.generation)
            for transfer in (TensorTransfer.NONE, TensorTransfer.H2D):

                def forward(orch, args, _cfg):
                    tensor = args.tensor(0)
                    owner = tensor.buffer.identity
                    assert (owner.owner_instance_id, owner.buffer_id, owner.generation) == identity
                    assert tensor.byte_offset == 4 and args.transfer(0) == transfer
                    values = TaskArgs()
                    values.add_tensor(tensor, TensorArgType.INOUT, transfer=args.transfer(0))
                    for i in range(args.scalar_count()):
                        values.add_scalar(args.scalar(i))
                    orch.submit_sub(get_inner_handle(digest.hex()), values)

                fn = root.register(forward)
                try:
                    with backing.host_view() as view:
                        view[:] = struct.pack("<6f", *([-5.0] * 6))
                    args = TaskArgs()
                    args.add_tensor(
                        backing.tensor((4,), DataType.FLOAT32, byte_offset=4), TensorArgType.INOUT, transfer=transfer
                    )
                    args.add_scalar(7)
                    args.add_scalar(11)
                    root.run(lambda orch, _args, cfg: orch.submit_next_level(fn, args, cfg, worker=0))
                    with backing.host_view() as view:
                        assert struct.unpack("<6f", view) == (-5, 7, 11, -5, -5, -5)
                finally:
                    root.unregister(fn)
    finally:
        root.release_buffer(backing)


def test_mpi_reexport_preserves_identity_transfer_scalars_and_shared_pages(monkeypatch):
    topology = MpiDirectTopology.from_dict(
        {
            "controller_host": "localhost",
            "executor_ranks": [
                {"rank": 1, "worker_id": 0, "host": "localhost", "platform": "a2a3sim", "num_sub_workers": 1},
            ],
        }
    )
    run_mpi_app(monkeypatch, topology, "test_worker.test_l4_reexport:reexport_application")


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
        backend_kind=BackendKind.POSIX_SHM,
        nbytes=1024,
        body=b"shared-test-allocation",
    )
    w = Worker(level=3, num_sub_workers=0)
    h_prime = w._reexport(source)
    assert h_prime.identity == src_identity  # identity invariant across the edge
    assert h_prime.base == 0 and h_prime.shm is None  # no map on the forwarding hop
    assert h_prime.backend_kind == source.backend_kind and h_prime.body == source.body
    # A ref built over H' carries the same identity a downstream consumer keys deps on.
    assert h_prime.tensor((4,), _F32).buffer.identity == src_identity
