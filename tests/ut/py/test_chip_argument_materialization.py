# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Accepted local and mailbox arguments share one chip-POD conversion."""

import copy
import ctypes
import struct

import pytest
from simpler.buffer import (
    AccessMode,
    AddressSpace,
    BackendKind,
    ImportContext,
    ImportedBuffer,
    ImportRegistry,
    TensorTransfer,
    create_host_shared_buffer,
    mint_owner_instance_id,
    wrap_device_malloc,
    wrap_fork_inherited,
)
from simpler.comm_endpoints import DEVICE_AICPU
from simpler.task_interface import (
    ArgDirection,
    ChipStorageTaskArgs,
    DataType,
    TaskArgs,
    Tensor,
    TensorArgType,
    _materialize_chip_task_args,
    read_args_from_blob,
)

from tests.ut.py.test_worker._wire_blob import encode_blob, encode_tensor


@pytest.mark.parametrize("registered", [False, True], ids=["resolved", "registered"])
def test_materialized_chip_args_own_independent_storage_after_failed_conversion(registered):
    from _task_interface import _RegisteredImports, materialize_task_args  # noqa: PLC0415

    imports = _RegisteredImports()
    args = TaskArgs()

    def materialize(bases):
        bindings = [(base, int(AddressSpace.DEVICE), int(TensorTransfer.NONE)) for base in bases]
        if registered:
            resolved = iter(bindings)
            return imports.materialize(args, False, lambda *_: next(resolved))
        return materialize_task_args(args, bindings)

    empty = materialize([])
    device = wrap_device_malloc(0x1000, 64, mint_owner_instance_id(), 1)
    for offset in (0, 4):
        args.add_tensor(device.tensor((1,), DataType.FLOAT32, byte_offset=offset))
    args.add_scalar(0xFFFFFFFFFFFFFFFF)
    first = materialize([0x1000, 0x2000])
    with pytest.raises(ValueError, match="invalid address range"):
        materialize([0x3000, 0])
    second = materialize([0x4000, 0x5000])
    args.clear()
    assert isinstance(first, ChipStorageTaskArgs)
    assert len(empty) == 0
    assert first.tensor(1).data == 0x2004
    assert first.scalar(0) == 0xFFFFFFFFFFFFFFFF
    assert second.tensor(1).data == 0x5004
    first.clear()
    assert second.tensor_count() == 2 and second.scalar_count() == 1


@pytest.mark.parametrize("mailbox", [False, True], ids=["local", "mailbox"])
def test_materialization_preserves_views_transfers_and_scalar_bits(mailbox):
    owner = mint_owner_instance_id()
    host = create_host_shared_buffer(128, owner, 1)
    device = wrap_device_malloc(0x4000, 64, owner, 2)
    registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=owner))
    try:
        views = [
            Tensor(host, shapes=(2, 3), strides=(4, 1), byte_offset=4, dtype=DataType.FLOAT32),
            Tensor(host, shapes=(2,), byte_offset=32, dtype=DataType.FLOAT32),
            Tensor(device, shapes=(2,), byte_offset=16, dtype=DataType.INT32),
        ]
        transfers = [TensorTransfer.NONE, TensorTransfer.H2D, TensorTransfer.NONE]
        bits = (0xFFFFFFFFFFFFFFFF, 0x8000000000000001, 0x7FC00001)
        args = TaskArgs()
        tags = [TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING, TensorArgType.INOUT]
        directions = [ArgDirection.IN, ArgDirection.OUT, ArgDirection.INOUT]
        for view, tag, transfer in zip(views, tags, transfers, strict=True):
            args.add_tensor(view, tag, transfer=transfer, no_dep=True)
        for word in bits:
            args.add_scalar(word)
        if mailbox:
            blob = ctypes.create_string_buffer(encode_blob(views, bits, transfers, tags))
            args = read_args_from_blob(ctypes.addressof(blob), len(blob))
        image = _materialize_chip_task_args(args, registry)
        imported = registry.require(host.identity)
        assert imported.shm is not None and imported.shm.buf is not None
        assert image.tensor_count() == 3 and image.scalar_count() == len(bits)
        for i, view in enumerate(views):
            tensor = image.tensor(i)
            assert tensor.data == (imported.base if i < 2 else device.base) + view.byte_offset
            assert tensor.shapes == view.shapes and tensor.strides == view.strides
            assert tensor.dtype.value == view.dtype
            assert tensor.address_space == (AddressSpace.HOST if i < 2 else AddressSpace.DEVICE)
            assert image.transfer(i) == transfers[i]
            assert args.tag(i) == image.tag(i) == tags[i]
            assert args.direction(i) == image.direction(i) == directions[i]
            assert args.no_dep(i) == (not mailbox)
        assert tuple(image.scalar(i) for i in range(len(bits))) == bits

        args.clear()
        args.add_scalar(7)
        following = _materialize_chip_task_args(args, registry)
        assert following.tensor_count() == 0 and following.scalar(0) == 7
        assert image.tensor_count() == 3 and image.scalar(0) == bits[0]
        assert registry.require(host.identity) is imported
    finally:
        registry.close()
        host.close()


@pytest.mark.parametrize("registered", [False, True])
def test_materialization_rechecks_grant_after_direction_change(registered):
    from _task_interface import _RegisteredImports, materialize_task_args  # noqa: PLC0415

    device = wrap_device_malloc(0x1000, 64, mint_owner_instance_id(), 1)
    device.access = AccessMode.READ
    args = TaskArgs()
    args.add_tensor(device.tensor((1,), DataType.FLOAT32), no_dep=True)
    args.set_tag(0, TensorArgType.OUTPUT)
    binding = (device.base, int(AddressSpace.DEVICE), int(TensorTransfer.NONE))
    with pytest.raises(ValueError, match="access grant"):
        if registered:
            _RegisteredImports().materialize(args, False, lambda *_: binding)
        else:
            materialize_task_args(args, [binding])


@pytest.mark.parametrize(("wse", "tensors", "scalars"), [(False, 256, 128), (True, 1024, 512)])
def test_materialized_chip_storage_checks_each_limit(wse, tensors, scalars):
    owner = mint_owner_instance_id()
    device = wrap_device_malloc(0x1000, 64, owner, 1)
    view = device.tensor((1,), DataType.INT32)
    registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=owner))
    try:
        args = TaskArgs()
        for _ in range(tensors):
            args.add_tensor(view, transfer=TensorTransfer.NONE)
        for value in range(scalars):
            args.add_scalar(value)
        assert _materialize_chip_task_args(args, registry, wse=wse) is not None

        args.add_scalar(scalars)
        with pytest.raises(IndexError, match="scalar capacity"):
            _materialize_chip_task_args(args, registry, wse=wse)
        args.clear()
        for _ in range(tensors + 1):
            args.add_tensor(view, transfer=TensorTransfer.NONE)
        with pytest.raises(IndexError, match="tensor capacity"):
            _materialize_chip_task_args(args, registry, wse=wse)
    finally:
        registry.close()


def test_repeated_binding_uses_current_view_scalar_and_transfer():
    owner = mint_owner_instance_id()
    host = create_host_shared_buffer(128, owner, 1)
    registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=owner))
    try:
        for step, transfer in enumerate((TensorTransfer.H2D, TensorTransfer.H2D, TensorTransfer.NONE)):
            args = TaskArgs()
            view = host.tensor((step + 1,), DataType.FLOAT32, strides=(step + 1,), byte_offset=step * 4)
            args.add_tensor(view, transfer=transfer)
            args.add_tensor(view, transfer=TensorTransfer.NONE)
            args.add_scalar(step)
            image = _materialize_chip_task_args(args, registry)
            tensor = image.tensor(0)
            assert tensor.data == registry.require(host.identity).base + view.byte_offset
            assert tensor.shapes == view.shapes and tensor.strides == view.strides
            assert image.scalar(0) == step and image.transfer(0) == transfer

        mapped = TaskArgs()
        mapped.add_tensor(view, transfer=TensorTransfer.MAP)
        mapped.add_tensor(view, transfer=TensorTransfer.NONE)
        with pytest.raises(ValueError, match="MAP requires a prepared device endpoint"):
            _materialize_chip_task_args(mapped, registry)
    finally:
        registry.close()
        host.close()


@pytest.mark.parametrize("mailbox", [False, True], ids=["local", "mailbox"])
def test_resident_import_checks_current_descriptor_and_rebinds_after_release(mailbox):
    owner = mint_owner_instance_id()
    registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=owner))

    def bind(base):
        stable = wrap_device_malloc(0x1000, 64, owner, 1)
        changing = wrap_device_malloc(base, 64, owner, 2)
        views = [Tensor(buf, shapes=(2,), byte_offset=4, dtype=DataType.INT32) for buf in (stable, changing)]
        args = TaskArgs()
        if mailbox:
            blob = ctypes.create_string_buffer(encode_blob(views, (), [TensorTransfer.NONE] * 2))
            args = read_args_from_blob(ctypes.addressof(blob), len(blob))
        else:
            for view in views:
                args.add_tensor(view)
        return _materialize_chip_task_args(args, registry)

    try:
        assert bind(0x2000).tensor(1).data == 0x2004
        identity = wrap_device_malloc(0x2000, 64, owner, 2).identity
        registry.require(identity).base = 0x4000
        assert bind(0x2000).tensor(1).data == 0x4004
        with pytest.raises(ValueError, match="different descriptor"):
            bind(0x3000)
        registry.unregister(identity)
        assert bind(0x3000).tensor(1).data == 0x3004
        assert bind(0x3000).tensor(0).data == 0x1004
    finally:
        registry.close()


def test_imported_buffer_shallow_copy_has_independent_binding_fields():
    device = wrap_device_malloc(0x1000, 64, mint_owner_instance_id(), 1)
    backing = ImportedBuffer(device.identity, 0x2000, 64)
    clone = copy.copy(backing)
    clone.base = device.base
    clone.address_space = AddressSpace.DEVICE
    clone.descriptor = device.to_descriptor()
    assert (backing.base, backing.address_space, backing.descriptor) == (0x2000, AddressSpace.HOST, None)
    assert clone.descriptor == device.to_descriptor()
    clone.descriptor = None
    assert clone.descriptor is None


def test_first_import_checks_owner_even_after_reusing_an_adapter_decision():
    owner = mint_owner_instance_id()
    registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=owner, mailbox=True))
    local = wrap_device_malloc(0x1000, 64, owner, 1)
    foreign = wrap_device_malloc(0x2000, 64, mint_owner_instance_id(), 2)
    try:
        args = _member_args(False, local, foreign)
        with pytest.raises(ValueError, match="unrelated"):
            _materialize_chip_task_args(args, registry)
        assert registry.require(local.identity).base == local.base
    finally:
        registry.close()


def _member_args(group, *buffers, scalar=101):
    """Select the same four-byte offset directly or via rank one's column stride."""
    from _task_interface import _read_group_member  # noqa: PLC0415

    if not group:
        args = TaskArgs()
        for buffer in buffers:
            args.add_tensor(buffer.tensor((2,), DataType.FLOAT32, byte_offset=4))
        args.add_scalar(scalar)
        return args

    frame = bytearray(struct.pack("<IIIIQ", 0x53504D44, 2, len(buffers), 1, 7))
    for buffer in buffers:
        frame.extend(struct.pack("<qqIBBH", 0, 4, 1, 255, TensorArgType.INPUT.value, 0))
        frame.extend(encode_tensor(buffer.tensor((2,), DataType.FLOAT32)))
    frame.extend(struct.pack("<IQQ", 2, 0, scalar))
    args = _read_group_member(frame, 1, 2, 7)
    frame[:] = bytes(len(frame))  # The mailbox can reuse the request before address resolution.
    return args


@pytest.mark.parametrize("group", [False, True], ids=["task", "group"])
def test_mailbox_binds_live_device_address_and_borrows_host_only_for_this_call(group):
    owner = mint_owner_instance_id()
    registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=owner, mailbox=True))
    device = wrap_device_malloc(0x1000, 64, owner, 1)
    host = wrap_fork_inherited(0x2000, 64, owner, 2, backend_kind=BackendKind.FORK_SHM)
    moved = wrap_fork_inherited(0x3000, 64, owner, 2, backend_kind=BackendKind.FORK_SHM)
    try:
        first = _materialize_chip_task_args(_member_args(group, device, host, host), registry)
        with pytest.raises(ValueError, match="different descriptor"):
            _materialize_chip_task_args(_member_args(group, device, host, moved), registry)

        args = _member_args(group, device, moved, scalar=102)
        registry.require(device.identity).base = 0x4000
        second = _materialize_chip_task_args(args, registry)
        assert [first.tensor(i).data for i in range(3)] == [0x1004, 0x2004, 0x2004]
        assert [second.tensor(i).data for i in range(2)] == [0x4004, 0x3004]
        assert first.scalar(0) == 101 and second.scalar(0) == 102
        assert second.transfer(1) == TensorTransfer.H2D
    finally:
        registry.close()


@pytest.mark.parametrize("group", [False, True], ids=["task", "group"])
def test_mailbox_import_checks_borrowed_aliases_even_after_conversion_failure(group):
    owner = mint_owner_instance_id()
    registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=owner, mailbox=True))
    invalid = wrap_device_malloc(0x1000, 64, owner, 1)
    borrowed = wrap_fork_inherited(0x2000, 64, owner, 2, backend_kind=BackendKind.FORK_SHM)
    fresh = wrap_device_malloc(0x3000, 64, owner, 3)
    conflict = wrap_device_malloc(0x4000, 64, owner, 2)
    try:
        registry.materialize(invalid.to_descriptor()).base = 0
        args = _member_args(group, invalid, borrowed, fresh, conflict)
        with pytest.raises(ValueError, match="different descriptor"):
            _materialize_chip_task_args(args, registry)
        assert registry.require(fresh.identity).base == fresh.base
    finally:
        registry.close()


@pytest.mark.parametrize("mailbox", [False, True], ids=["local", "no-fork"])
def test_inherited_address_requires_a_fork_and_only_mailboxes_can_borrow(mailbox):
    owner = mint_owner_instance_id()
    registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, mailbox=mailbox, fork_inherited=not mailbox))
    host = wrap_fork_inherited(0x2000, 64, owner, 1, backend_kind=BackendKind.FORK_SHM)
    try:
        args = _member_args(False, host)
        if mailbox:
            with pytest.raises(ValueError, match="fork-inherited VA"):
                _materialize_chip_task_args(args, registry)
        else:
            _materialize_chip_task_args(args, registry)
            assert registry.require(host.identity).base == host.base
    finally:
        registry.close()


def test_partial_import_calls_resolver_only_for_missing_or_mapped_arguments(monkeypatch):
    owner = mint_owner_instance_id()
    registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=owner))
    host = create_host_shared_buffer(32, owner, 1)
    first = wrap_device_malloc(0x1000, 32, owner, 2)
    second = wrap_device_malloc(0x2000, 32, owner, 3)
    calls = []
    resolve = registry._resolve_argument_locked

    def record(tensor, transfer):
        calls.append((tensor.buffer.identity, transfer))
        if transfer == TensorTransfer.MAP:
            return 0x3000, int(AddressSpace.DEVICE), int(TensorTransfer.NONE)
        return resolve(tensor, transfer)

    try:
        registry.materialize(first.to_descriptor())
        monkeypatch.setattr(registry, "_resolve_argument_locked", record)
        args = TaskArgs()
        for buffer in (first, second, first):
            args.add_tensor(buffer.tensor((2,), DataType.FLOAT32))
        args.add_tensor(host.tensor((2,), DataType.FLOAT32), transfer=TensorTransfer.MAP)
        args.add_tensor(second.tensor((2,), DataType.FLOAT32, byte_offset=4))
        image = _materialize_chip_task_args(args, registry)
        assert [image.tensor(i).data for i in range(5)] == [0x1000, 0x2000, 0x1000, 0x3000, 0x2004]
        assert calls == [(second.identity, TensorTransfer.NONE), (host.identity, TensorTransfer.MAP)]
    finally:
        registry.close()
        host.close()


def test_import_resolver_cannot_silently_change_argument_count(monkeypatch):
    owner = mint_owner_instance_id()
    registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=owner))
    device = wrap_device_malloc(0x1000, 64, owner, 1)
    args = TaskArgs()
    args.add_tensor(device.tensor((2,), DataType.FLOAT32, byte_offset=4))
    resolve = registry._resolve_argument_locked

    def grow(tensor, transfer):
        for _ in range(16):
            args.add_tensor(device.tensor((2,), DataType.FLOAT32))
        return resolve(tensor, transfer)

    try:
        monkeypatch.setattr(registry, "_resolve_argument_locked", grow)
        with pytest.raises(ValueError, match="argument binding count mismatch"):
            _materialize_chip_task_args(args, registry)
    finally:
        registry.close()


def test_import_stops_if_resolver_clears_the_remaining_arguments(monkeypatch):
    owner = mint_owner_instance_id()
    registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=owner))
    args = TaskArgs()
    first = wrap_device_malloc(0x1000, 64, owner, 1)
    second = wrap_device_malloc(0x2000, 64, owner, 2)
    for device in (first, second):
        args.add_tensor(device.tensor((2,), DataType.FLOAT32))
    resolve = registry._resolve_argument_locked
    calls = []

    def shrink(tensor, transfer):
        calls.append(tensor.buffer.identity)
        args.clear()
        return resolve(tensor, transfer)

    try:
        monkeypatch.setattr(registry, "_resolve_argument_locked", shrink)
        with pytest.raises(ValueError, match="argument binding count mismatch"):
            _materialize_chip_task_args(args, registry)
        assert calls == [first.identity]
    finally:
        registry.close()


def test_import_error_precedes_chip_conversion_failure():
    owner = mint_owner_instance_id()
    registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=owner))
    first = wrap_device_malloc(0x1000, 32, owner, 1)
    other = wrap_device_malloc(0x2000, 32, owner, 2)
    conflict = wrap_device_malloc(0x3000, 32, owner, 2)
    try:
        registry.materialize(first.to_descriptor()).base = 0
        args = TaskArgs()
        for buffer in (first, other):
            args.add_tensor(buffer.tensor((2,), DataType.FLOAT32))
        with pytest.raises(ValueError, match="invalid address range"):
            _materialize_chip_task_args(args, registry)
        assert registry.require(other.identity).base == other.base
        args.add_tensor(conflict.tensor((2,), DataType.FLOAT32))
        with pytest.raises(ValueError, match="different descriptor"):
            _materialize_chip_task_args(args, registry)
    finally:
        registry.close()


@pytest.mark.parametrize("args", [None, object(), ChipStorageTaskArgs()])
def test_address_free_type_gate_precedes_import(args, monkeypatch):
    registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU))

    def forbidden(*_):
        pytest.fail("unsupported arguments reached buffer import")

    monkeypatch.setattr(registry, "_materialize_chip_args", forbidden)
    with pytest.raises(TypeError, match="address-free TaskArgs"):
        _materialize_chip_task_args(args, registry)


def test_registered_imports_reject_callable_references():
    registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU))
    args = TaskArgs()._with_callable_refs([bytes(32)])
    with pytest.raises(ValueError, match="callable references"):
        registry._materialize_chip_args(args)


def test_resolution_failure_leaves_existing_imports_owned_by_the_caller():
    owner = mint_owner_instance_id()
    host = create_host_shared_buffer(32, owner, 1)
    foreign = wrap_device_malloc(0x4000, 32, mint_owner_instance_id(), 2)
    registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=owner))
    try:
        args = TaskArgs()
        args.add_tensor(Tensor(host, shapes=(2,), dtype=DataType.FLOAT32))
        _materialize_chip_task_args(args, registry)
        imported = registry.require(host.identity)
        args.add_tensor(Tensor(foreign, shapes=(2,), dtype=DataType.FLOAT32))
        with pytest.raises(ValueError):
            _materialize_chip_task_args(args, registry)
        assert registry.require(host.identity) is imported
        assert imported.shm is not None
        view = imported.shm.buf
        assert view is not None
        view[:4] = b"KEEP"
        assert host.shm is not None and host.shm.buf is not None
        assert bytes(host.shm.buf[:4]) == b"KEEP"
    finally:
        registry.close()
        host.close()
    assert imported.shm.buf is None
