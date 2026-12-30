# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Physical SRAM handoff checks at the WSE runner boundary."""

from dataclasses import replace
from threading import Lock
from types import SimpleNamespace

import pytest
from simpler.task_interface import DataType

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.resource_audit import (
    Access,
    Address,
    Handoff,
    Payload,
    Replica,
    SramLedger,
    Transfer,
    physical_counts,
    validate_handoffs,
)

LOCAL = (3, 17)
PEER = (3, 4)
REMOTE = (0, 17)
ROTATION = Address(LOCAL, 21, 128, 2048, DataType.FLOAT32.value, (8, 32, 2), (64, 2, 1))
READ = Access("Rotation", 7, LOCAL, ROTATION, "TLOAD", "read")
CONTENT = Payload(7, 11, "fp32")
LIVE = Replica(CONTENT, 1, 9)
PLAN = Handoff(LOCAL, CONTENT, 3, 6)


def verify(access, replica=LIVE, expected=PLAN):
    plan = {(access.field, access.rank, access.direction): expected}
    validate_handoffs([access], plan, {access.address: replica})


def test_local_compute_and_counts():
    verify(READ)
    verify(replace(READ, direction="write", instruction="TSTORE"))
    other = [replace(READ, executing=core) for core in (LOCAL, PEER, REMOTE)]
    assert physical_counts([READ, *other]) == {"Rotation": (1, 1, 1)}


@pytest.mark.parametrize("owner", [PEER, REMOTE])
@pytest.mark.parametrize("direction", ["read", "write"])
def test_equal_replica_on_wrong_core(owner, direction):
    event = replace(READ, address=replace(ROTATION, owner=owner), direction=direction)
    with pytest.raises(AssertionError, match="remote computation") as error:
        verify(event)
    assert f"Rotation rank=7 owner={owner} executing={LOCAL}" in str(error.value)


@pytest.mark.parametrize(
    ("replica", "cause"),
    [
        (replace(LIVE, payload=replace(CONTENT, shard=6)), "wrong shard"),
        (replace(LIVE, payload=replace(CONTENT, version=10)), "wrong version"),
        (replace(LIVE, payload=replace(CONTENT, encoding="bf16")), "wrong encoding"),
        (replace(LIVE, ready=4), "lifetime"),
        (replace(LIVE, reuse=6), "lifetime"),
    ],
)
def test_local_invalid_replica(replica, cause):
    with pytest.raises(AssertionError, match=f"Rotation rank=7 owner=.*executing=.*{cause}"):
        verify(READ, replica)


def test_collective_and_directory_order():
    transfer = Transfer("ReduceScatter", (LOCAL, PEER), (7, 8), 2048, 2, 6, 7)
    expected = replace(PLAN, transfer=transfer)
    access = replace(READ, address=replace(ROTATION, owner=PEER), transfer=transfer)
    verify(access, expected=expected)
    assert not physical_counts([access])
    with pytest.raises(AssertionError, match="Rotation rank=7 owner=.*executing=.*directory order"):
        verify(replace(access, transfer=replace(transfer, directory=(8, 7))), expected=expected)
    for bad in (replace(transfer, nbytes=1024), replace(transfer, complete=10), replace(transfer, members=(LOCAL,))):
        with pytest.raises(AssertionError, match="invalid communication"):
            verify(replace(access, transfer=bad), expected=expected)
    with pytest.raises(AssertionError, match="wrong access class"):
        verify(access)


def test_role_coverage_and_layout():
    plan = {("Rotation", 7, "read"): PLAN}
    with pytest.raises(AssertionError, match="missing active roles"):
        validate_handoffs([], plan, {})
    with pytest.raises(AssertionError, match="duplicate role"):
        validate_handoffs([READ, READ], plan, {ROTATION: LIVE})
    with pytest.raises(AssertionError, match="range or layout"):
        validate_handoffs([READ], plan, {replace(ROTATION, strides=(1, 2, 64)): LIVE})


def test_resolve_root_and_direct_views_without_allocator_padding():
    window = SimpleNamespace(identity=88, nbytes=4096)
    allocation = SimpleNamespace(identity=21, nbytes=2176, closed=False)
    worker = SimpleNamespace(
        _fixed_memory_lock=Lock(),
        _fixed_windows={(0, LOCAL[1]): window},
        _fixed_memory_source_device=lambda _worker_id: LOCAL[0],
        _fixed_allocations={21: (allocation, 88, 512, 2304)},
    )
    ledger = SramLedger(worker)
    root = SimpleNamespace(buffer=window, byte_offset=0)
    layout = dict(dtype=ROTATION.dtype, shapes=ROTATION.shape, strides=ROTATION.strides)
    arguments = SimpleNamespace(tensor_count=lambda: 2, tensor=lambda slot: [None, root][slot])
    assert ledger.resolve_native(arguments, dict(window=1, offset=640, **layout)) == ROTATION
    with pytest.raises(ValueError, match="invalid root window"):
        ledger.resolve_native(arguments, dict(window=-1, offset=640, **layout))
    assert ledger.resolve(SimpleNamespace(buffer=allocation, byte_offset=128, **layout)) == ROTATION
    with pytest.raises(ValueError, match="live SRAM allocation"):
        ledger.resolve(root, dict(offset=644, **layout))
    worker._fixed_allocations.clear()
    with pytest.raises(ValueError, match="live SRAM allocation"):
        SramLedger(worker).resolve(root, dict(offset=640, **layout))


def test_fixed_borrow_requires_exact_protection_and_excludes_frame_padding():
    window = SimpleNamespace(identity=11, nbytes=4096)
    buffer = SimpleNamespace(identity=22, nbytes=100, closed=False)
    worker = SimpleNamespace(
        _fixed_memory_lock=Lock(),
        _fixed_windows={(0, LOCAL[1]): window},
        _fixed_memory_source_device=lambda _worker_id: LOCAL[0],
        _fixed_allocations={22: (buffer, 11, 0, 128)},
        _fixed_input_ranges={(11, 104, 4), (11, 128, 4)},
    )
    ledger = SramLedger(worker)
    view = SimpleNamespace(buffer=window, byte_offset=128, dtype=DataType.UINT8.value, shapes=(4,), strides=(1,))
    with pytest.raises(ValueError, match="unprotected"):
        ledger.include_borrowed(worker, view, 8)
    ledger.include_borrowed(worker, view, 4)
    ledger.include_borrowed(worker, view, 4)
    assert ledger.resolve(view).owner == LOCAL
    view.byte_offset = 104
    with pytest.raises(ValueError, match="overlaps"):
        ledger.include_borrowed(worker, view, 4)
