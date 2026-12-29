# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""URMA uses proven ordinary GM operands without changing the L2 alias rules."""

import contextlib
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable
from tests.st.wse.host_build_graph.shared_sram.program import upload

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
]

KERNELS = Path(__file__).parent / "kernels"
OFFSET = 65536
WORDS = 16


@pytest.mark.device_count(1)
@pytest.mark.parametrize(("pitch", "output"), [(4, True), (2, False), (2, True)])
def test_l2_managed_self_alias(st_platform, st_device_ids, capfd, pitch, output):
    """A read may alias itself; a writable view must not conceal overlapping runs."""
    program = build_callable(
        st_platform,
        KERNELS,
        "ordinary_alias_orchestration.cpp",
        [D.OUT if output else D.IN, D.SCALAR],
        [("ordinary_alias_kernel.cpp", [D.IN]), ("ordinary_alias_kernel.cpp", [D.OUT])],
        pools=((2, 256),),
    )
    worker = Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")
    rejected = pitch == 2 and output
    try:
        handle = worker.register(program)
        worker.init()
        address = worker.device_memory().get_base_addr(coreid=2) + 1024
        args = TaskArgs()
        args.add_tensor(
            address.tensor((2, 4), DataType.UINT8, strides=(pitch, 1)),
            TensorArgType.OUTPUT_EXISTING if output else TensorArgType.INPUT,
        )
        args.add_scalar(output)
        if rejected:
            with pytest.raises(RuntimeError):
                worker.submit(handle, args).wait(timeout=30)
            assert "overlapping WSE outputs in one Task" in capfd.readouterr().err
        else:
            worker.submit(handle, args).wait(timeout=30)
    finally:
        with contextlib.suppress(RuntimeError) if rejected else contextlib.nullcontext():
            worker.close()


@pytest.mark.device_count(1)
@pytest.mark.parametrize("mode", [0, 1, 2], ids=["read", "write", "read-write"])
def test_l2_out_entry_permissions(st_platform, st_device_ids, capfd, mode):
    """An entry OUT is writable, but cannot be consumed before a covering graph write."""
    program = build_callable(
        st_platform,
        KERNELS,
        "ordinary_alias_orchestration.cpp",
        [D.OUT, D.SCALAR],
        [("ordinary_alias_kernel.cpp", [role]) for role in (D.IN, D.OUT, D.INOUT)],
        pools=((2, 256),),
    )
    worker = Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")
    rejected = mode != 1
    try:
        handle = worker.register(program)
        worker.init()
        address = worker.device_memory().get_base_addr(coreid=2) + 1024
        args = TaskArgs()
        args.add_tensor(address.tensor((4,), DataType.UINT32), TensorArgType.OUTPUT_EXISTING)
        args.add_scalar(mode)
        if rejected:
            with pytest.raises(RuntimeError):
                worker.submit(handle, args).wait(timeout=30)
            assert "unwritten WSE storage external" in capfd.readouterr().err
        else:
            worker.submit(handle, args).wait(timeout=30)
    finally:
        with contextlib.suppress(RuntimeError) if rejected else contextlib.nullcontext():
            worker.close()


def _read(worker, addr):
    buffer = worker.create_buffer(WORDS * 4)
    try:
        worker.copy_from(buffer, addr)
        return np.frombuffer(bytes(buffer.host_view()), dtype=np.uint32)
    finally:
        worker.release_buffer(buffer)


@pytest.mark.device_count(2)
@pytest.mark.parametrize(
    "mode",
    [0, 1, 2, 3, 4],
    ids=["write", "read", "read-output-only", "read-unbound", "read-explicit-hole"],
)
def test_independent_home_gm(st_platform, st_device_ids, capfd, mode):
    """Only submitted, entry-readable or writable ordinary GM views extend a run binding."""
    roles = [D.SCALAR] * 4
    program = build_callable(
        st_platform,
        KERNELS,
        "independent_gm_orchestration.cpp",
        [D.IN, *roles],
        [("independent_gm_exchange.cpp", [D.IN, *roles]), ("independent_gm_exchange.cpp", [D.OUT, *roles])],
    )
    devices = list(st_device_ids)
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    rejected = mode >= 2
    try:
        entry = worker.register(program)
        worker.init()
        bindings, addresses = [], []
        expected = np.arange(100, 100 + WORDS, dtype=np.uint32)
        for rank, other in enumerate(reversed(devices)):
            memory = worker.device_memory(worker_id=rank)
            base = memory.get_base_addr(memory="global")
            addresses.append(base + OFFSET)
            upload(worker, addresses[-1], expected if rank == 0 else np.zeros(WORDS, dtype=np.uint32))
            # An unrelated explicit argument normally grants no rights to this data.
            # In mode 4 its physical bounding span surrounds the source with a hole:
            # ordinary independent INPUT must not add rights through that callable hole.
            bound = base + (OFFSET - 4) if mode == 4 and rank == 0 else base
            tensor = bound.tensor((2,), DataType.UINT32, strides=(18,))
            args = TaskArgs()
            args.add_tensor(tensor, TensorArgType.INPUT)
            for scalar in (
                rank,
                mode,
                memory.get_l2_addr(memory="global", deviceid=other) + OFFSET,
                addresses[-1].l2_addr,
            ):
                args.add_scalar(scalar)
            bindings.append(args)

        def launch(orch, _args, _config):
            orch.submit_next_level_group(entry, bindings, CallConfig(), workers=[0, 1])

        handle = worker.register(launch, kind="orch")
        if rejected:
            with pytest.raises(RuntimeError):
                worker.submit(handle).wait(timeout=60)
            assert "outside an ordinary callable binding" in capfd.readouterr().err
        else:
            worker.submit(handle).wait(timeout=60)
            np.testing.assert_array_equal(_read(worker, addresses[1]), expected)
    finally:
        with contextlib.suppress(RuntimeError) if rejected else contextlib.nullcontext():
            worker.close()


@pytest.mark.device_count(2)
@pytest.mark.parametrize("mode", [0, 1, 2], ids=["graph-output-then-input", "graph-input", "graph-inout"])
def test_graph_home_gm_entry_roles(st_platform, st_device_ids, capfd, mode):
    """Graph invocations preserve actual boundary roles, including replayed GM addresses."""
    program = build_callable(
        st_platform,
        KERNELS,
        "graph_gm_orchestration.cpp",
        [D.SCALAR] * 4,
        [
            ("graph_gm_operand.cpp", [D.OUT, D.SCALAR]),
            ("graph_gm_operand.cpp", [D.IN, D.SCALAR]),
            ("graph_gm_operand.cpp", [D.INOUT, D.SCALAR]),
            ("independent_gm_exchange.cpp", [D.OUT, D.SCALAR, D.SCALAR, D.SCALAR, D.SCALAR]),
        ],
    )
    devices = list(st_device_ids)
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    rejected = mode == 0
    try:
        entry = worker.register(program)
        worker.init()
        bindings, addresses = [], []
        expected = np.arange(100, 100 + WORDS, dtype=np.uint32)
        for rank in range(2):
            memory = worker.device_memory(worker_id=rank)
            base = memory.get_base_addr("global")
            addresses.append(base + OFFSET)
            upload(worker, addresses[-1], expected if rank == 0 else np.zeros(WORDS, dtype=np.uint32))
            # Replay on the actual source; the first Graph's address has different data.
            if rank == 0:
                upload(worker, base + 2 * OFFSET, np.zeros(WORDS, dtype=np.uint32))
            args = TaskArgs()
            for scalar in (
                rank,
                mode,
                memory.get_l2_addr("global", deviceid=devices[0]) + OFFSET,
                addresses[-1].l2_addr,
            ):
                args.add_scalar(scalar)
            bindings.append(args)

        def launch(orch, _args, _config):
            orch.submit_next_level_group(entry, bindings, CallConfig(), workers=[0, 1])

        handle = worker.register(launch, kind="orch")
        if rejected:
            with pytest.raises(RuntimeError):
                worker.submit(handle).wait(timeout=60)
            assert "outside an ordinary callable binding" in capfd.readouterr().err
        else:
            worker.submit(handle).wait(timeout=60)
            np.testing.assert_array_equal(_read(worker, addresses[1]), expected)
    finally:
        with contextlib.suppress(RuntimeError) if rejected else contextlib.nullcontext():
            worker.close()
