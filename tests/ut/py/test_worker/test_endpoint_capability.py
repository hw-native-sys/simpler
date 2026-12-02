# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""endpoint x address_space capability: a DEVICE tensor may not reach a host Python sub-worker.

A sub-worker maps its args into its own (host) process and hands them to torch, so a device address
there would be dereferenced as a host pointer. The submit-time check turns that into an error naming
the argument; the materialization check behind it covers any future submit path that skips the first.
"""

import ctypes
import re
import shutil
import sys

import pytest
from simpler.buffer import (
    AccessMode,
    AddressSpace,
    ImportContext,
    ImportRegistry,
    mint_owner_instance_id,
    wrap_device_malloc,
)
from simpler.comm_endpoints import DEVICE_AICPU, HOST_CPU, RegionAccessReasonCode
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from ._wire_blob import encode_blob


def _device_handle():
    return wrap_device_malloc(0xDEAD0000, 4096, mint_owner_instance_id(), buffer_id=1, access=AccessMode.READWRITE)


def mpi_sub_rejects_device_tensor():
    ran = []
    w = Worker.current()
    sub = w.register(lambda args: None)
    try:
        dev = _device_handle()

        def orch(orch_, args, config):
            ta = TaskArgs()
            ta.add_tensor(dev.tensor(shapes=(16,), dtype=DataType.FLOAT32), TensorArgType.INPUT)
            ran.append(True)
            orch_.submit_sub(sub, ta)

        with pytest.raises(ValueError, match="DEVICE-space"):
            w.run(orch)
        assert ran, "the orchestration fn never ran — the assertion above would pass vacuously"
    finally:
        w.close()


def mpi_sub_accepts_host_tensor():
    # The same call shape with a host backing goes through, so the guard is not blanket-rejecting.
    # The SUB runs in a distinct MPI rank, so the shared backing itself is the observable.
    def touch(args):
        args[0].buffer[:4] = b"\x2a\x00\x00\x00"

    w = Worker.current()
    sub = w.register(touch)
    try:
        buf = w.create_buffer(64)
        shm = buf.shm
        assert shm is not None

        def orch(orch_, args, config):
            ta = TaskArgs()
            ta.add_tensor(buf.tensor(shapes=(16,), dtype=DataType.INT32), TensorArgType.INOUT)
            orch_.submit_sub(sub, ta)

        w.run(orch)
        shm_buf = shm.buf
        assert shm_buf is not None
        with shm_buf:
            assert bytes(shm_buf[:4]) == b"\x2a\x00\x00\x00"
    finally:
        w.close()


@pytest.mark.parametrize("entry", ["mpi_sub_rejects_device_tensor", "mpi_sub_accepts_host_tensor"])
def test_mpi_sub_checks_physical_access_before_dispatch(entry):
    from simpler.mpi_direct_supervisor import run_supervisor  # noqa: PLC0415
    from simpler.mpi_direct_topology import MpiDirectTopology  # noqa: PLC0415

    pytest.importorskip("mpi4py")
    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if not launcher:
        return pytest.skip("requires MPI launcher")
    topology = MpiDirectTopology.local("a2a3sim", device_ids=[], num_sub_workers=1)
    reports = {}
    assert (
        run_supervisor(
            topology,
            f"tests.ut.py.test_worker.test_endpoint_capability:{entry}",
            controller_entry="app",
            mpirun_path=launcher,
            python_executable=sys.executable,
            cleanup_reports=reports,
        )
        == 0
    )
    assert set(reports) == {0, 1}


def test_sub_worker_materialization_refuses_a_device_tensor():
    # Depth behind the submit-time check: handed a blob directly, the host-side compute-leaf map
    # still refuses a device address rather than passing it to torch.
    dev = _device_handle()
    assert dev.address_space == AddressSpace.DEVICE
    blob = encode_blob([dev.tensor(shapes=(16,), dtype=DataType.FLOAT32)])
    src = ctypes.create_string_buffer(blob, len(blob))
    reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    try:
        with pytest.raises(ValueError, match="DEVICE-space"):
            reg.mapped_args_from_blob(ctypes.addressof(src), len(blob))
    finally:
        reg.close()


def test_host_endpoint_materialize_refuses_a_device_tensor_directly():
    # The same backstop, exercised through materialize() itself rather than mapped_args_from_blob —
    # any entry point onto a host ImportRegistry must refuse a DEVICE backing, not just the one that
    # mapped_args_from_blob happens to guard. This endpoint carries no owner nonce, so it is a SUB
    # child: it can neither map the backing nor ask anyone to copy it. A Worker, the other host
    # endpoint, does carry one and gets a delegated attachment instead (see test_buffer.py).
    dev = _device_handle()
    reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    with pytest.raises(ValueError, match="this endpoint is unrelated to"):
        reg.materialize(dev.to_descriptor())


def test_chip_materialization_refuses_a_foreign_chips_device_tensor():
    # Depth behind the submit-time provenance check (_child_prov_check_dispatch_locked's owner_worker_id
    # match): handed a blob directly, a chip endpoint's own ImportRegistry still refuses a device
    # backing minted by a Worker it does not belong to.
    dev = _device_handle()
    foreign_chip_owner = mint_owner_instance_id()
    reg = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=foreign_chip_owner))
    with pytest.raises(ValueError, match="this endpoint is unrelated to"):
        reg.materialize(dev.to_descriptor())


def test_device_backing_rejections_carry_the_endpoint_relation_reason_code():
    # Both materialize() rejections above are instances of the same capability-judgment question
    # the domain-scoped EndpointRegistry/RegionAccessService engine answers with
    # RegionAccessReasonCode.UNSUPPORTED_ENDPOINT_RELATION -- pinned here so the two mechanisms'
    # rejection vocabulary stays in sync rather than drifting back into two freeform strings.
    dev = _device_handle()

    host_reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    with pytest.raises(ValueError, match=re.escape(RegionAccessReasonCode.UNSUPPORTED_ENDPOINT_RELATION.value)):
        host_reg.materialize(dev.to_descriptor())

    foreign_chip_owner = mint_owner_instance_id()
    chip_reg = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=foreign_chip_owner))
    with pytest.raises(ValueError, match=re.escape(RegionAccessReasonCode.UNSUPPORTED_ENDPOINT_RELATION.value)):
        chip_reg.materialize(dev.to_descriptor())
