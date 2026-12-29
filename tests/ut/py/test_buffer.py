# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for simpler.buffer: identity/descriptor construction + create/import round trip.

The three wire types are the C++ structs of buffer.h bound directly, so what is pinned here is the
Python-visible contract over them — construction rejects what `validate_buffer_descriptor` rejects,
and equality and hashing ignore wire padding. There is no public `pack`/`unpack`; the only Python
byte path is the module-private 88-byte codec on `_task_interface`, and decode reuses the canonical
validator. Buffer descriptors, registries, and backing constructors come from `simpler.buffer`;
Tensor uses its canonical public import in `simpler.task_interface`.
"""

import ctypes
import os
import re
import subprocess
import sys
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from multiprocessing.shared_memory import SharedMemory
from unittest.mock import patch

import pytest
from _task_interface import (
    OWNER_INSTANCE_ID_BYTES,
    DataType,
    _decode_buffer_descriptor_wire,
    _encode_buffer_descriptor_wire,
)
from simpler import buffer as buffer_mod
from simpler.buffer import (
    AccessMode,
    AddressSpace,
    BackendKind,
    Buffer,
    BufferCapability,
    BufferDescriptor,
    CanonicalIdentity,
    ImportContext,
    ImportRegistry,
    MappedArg,
    TensorTransfer,
    capabilities_for_adapter,
    create_host_shared_buffer,
    intern_worker_path,
    mint_owner_instance_id,
    re_export,
    select_adapter,
    wrap_device_malloc,
    wrap_fork_inherited,
    wrap_vmm_window,
)
from simpler.comm_endpoints import (
    DEVICE_AICPU,
    HOST_CPU,
    AdapterKind,
    AdapterProfile,
    BufferAccessQuery,
    RegionAccessReasonCode,
    buffer_adapter_candidates,
)
from simpler.host_ddr_l3 import ChildHostMappings
from simpler.task_interface import ChipStorageTaskArgs, ChipTensor, TaskArgs, Tensor, TensorArgType

_OID = bytes(range(0xA0, 0xA0 + OWNER_INSTANCE_ID_BYTES))


def test_wire_tensor_and_device_pod_are_distinct_types():
    # The whole point of the two names: one address-free argument, one GM-address-bearing POD. An
    # alias here would give `Tensor` a second meaning and every later cutover would have to keep it.
    assert ChipTensor is not Tensor


def test_task_args_takes_the_wire_tensor():
    # `TaskArgs.add_tensor` takes the wire `Tensor`, and simpler.task_interface re-exports it: the
    # public submit surface names the type its own submit call accepts.
    import simpler.task_interface as ti  # noqa: PLC0415

    assert ti.Tensor is Tensor

    h = create_host_shared_buffer(64, mint_owner_instance_id(), buffer_id=1)
    try:
        args = ti.TaskArgs()
        args.add_tensor(h.tensor(shapes=(16,), dtype=DataType.FLOAT32))
        assert args.tensor_count() == 1
    finally:
        h.close()


@pytest.mark.parametrize("device", [False, True])
def test_tensor_constructor_views_buffer_without_touching_storage(device):
    wrap = wrap_device_malloc if device else wrap_fork_inherited
    backing = wrap(1, 64, mint_owner_instance_id(), 1)
    view = Tensor(backing, shapes=(2, 3), dtype=DataType.FLOAT32, strides=(4, 1), byte_offset=4)
    assert view.buffer == backing.to_descriptor()
    assert view.shapes == (2, 3) and view.strides == (4, 1) and view.byte_offset == 4
    assert view == backing.tensor((2, 3), DataType.FLOAT32, (4, 1), 4)
    args = TaskArgs()
    args.add_tensor(view)
    assert args.tensor(0) == view
    backing.nbytes = 128
    assert view.buffer.nbytes == 64
    backing.close()
    with pytest.raises(ValueError, match="released"):
        Tensor(backing, shapes=(1,), dtype=DataType.FLOAT32)


@pytest.mark.parametrize("wrap", [wrap_fork_inherited, wrap_device_malloc])
def test_tensor_index_preserves_backing_and_view_geometry(wrap):
    backing = wrap(1, 1024, mint_owner_instance_id(), 1)
    x = backing.tensor((3, 4, 6), DataType.FLOAT32, strides=(48, 10, 1), byte_offset=16)
    assert x[1] == backing.tensor((4, 6), DataType.FLOAT32, (10, 1), 208)
    assert x[1, :, :] == x[1]
    assert x[-1, 1:4:2, 2:] == backing.tensor((2, 4), DataType.FLOAT32, (20, 1), 448)
    assert x[1][2, 1:5] == x[1, 2, 1:5] == backing.tensor((4,), DataType.FLOAT32, (1,), 292)
    assert x[..., -2] == backing.tensor((3, 4), DataType.FLOAT32, (48, 10), 32)
    assert x[:, 1, -4:99].strides == (48, 1)
    assert x.byte_offset == 16 and x.shapes == (3, 4, 6)
    args = TaskArgs()
    args.add_tensor(x[1])
    assert args.tensor(0) == x[1]


def test_host_tensor_slices_six_axes_before_chip_materialization():
    backing = wrap_fork_inherited(4096, 256, mint_owner_instance_id(), 1)
    x = backing.tensor((2, 1, 1, 1, 1, 32), DataType.FLOAT32)
    assert x.shapes == (2, 1, 1, 1, 1, 32)
    assert x.strides == (32, 32, 32, 32, 32, 1)
    assert x[1, 0, 0, 0] == backing.tensor((1, 32), DataType.FLOAT32, byte_offset=128)


def test_wire_rank_and_extent_include_the_last_axis():
    backing = wrap_fork_inherited(4096, 256, mint_owner_instance_id(), 1)
    x = backing.tensor((1,) * 7 + (64,), DataType.FLOAT32)
    assert x[..., 1::2].shapes == (1,) * 7 + (32,)
    assert x[..., 1::2].byte_offset == 4
    with pytest.raises(ValueError, match="view extends past"):
        backing.tensor((1,) * 7 + (65,), DataType.FLOAT32)
    with pytest.raises(ValueError, match=r"Tensor ndims must be in \[1, 8\], got 9"):
        backing.tensor((1,) * 9, DataType.FLOAT32)


def test_tensor_index_rejects_invalid_or_unrepresentable_views():
    x = wrap_device_malloc(1, 1024, mint_owner_instance_id(), 1).tensor((2, 4), DataType.FLOAT16)
    for index in (2, -3, 1 << 128, (0, 4), (1, 2, 3), (Ellipsis, Ellipsis)):
        with pytest.raises(IndexError):
            _ = x[index]
    for index in (True, 1.5, [0], (None, 1)):
        with pytest.raises(TypeError):
            _ = x[index]
    with pytest.raises(IndexError, match="retain"):
        _ = x[0, 1]
    with pytest.raises(ValueError, match="empty"):
        _ = x[2:]
    with pytest.raises(ValueError, match="step"):
        _ = x[::-1]
    with pytest.raises(ValueError, match="step"):
        _ = x[::0]
    assert x[:: 1 << 30].strides == (4 << 30, 1)
    with pytest.raises(ValueError, match="stride"):
        _ = x[:: 1 << 62]


def test_tensor_constructor_consumes_iterables_once_and_preserves_legacy_descriptor_form():
    backing = wrap_device_malloc(1, 64, mint_owner_instance_id(), 1)
    view = Tensor(backing, shapes=iter((2, 3)), dtype=DataType.FLOAT32)
    assert view.strides == (3, 1)
    assert view == Tensor(backing.to_descriptor(), 0, (2, 3), (3, 1), DataType.FLOAT32)
    assert view == Tensor(backing.to_descriptor(), shapes=(2, 3), dtype=DataType.FLOAT32)
    strided = Tensor(backing, shapes=iter((2, 3)), strides=iter((4, 1)), dtype=DataType.FLOAT32)
    assert strided.strides == (4, 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shapes": (17,)},
        {"shapes": (2, 3), "strides": (32, 1)},
        {"shapes": (2,), "strides": (0,)},
        {"shapes": (1,), "byte_offset": 2},
    ],
)
def test_tensor_buffer_constructor_reuses_geometry_validation(kwargs):
    backing = wrap_device_malloc(1, 64, mint_owner_instance_id(), 1)
    with pytest.raises(ValueError):
        Tensor(backing, dtype=DataType.FLOAT32, **kwargs)


def test_tensor_constructor_rejects_untyped_descriptor_providers():
    class PretendBuffer:
        def to_descriptor(self):
            pytest.fail("an unrelated object's method must not be called")

    with pytest.raises(TypeError, match="Buffer"):
        Tensor(PretendBuffer(), shapes=(1,), dtype=DataType.FLOAT32)


def test_tensor_buffer_type_lookup_is_lazy_and_cached():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import builtins
                original_import = builtins.__import__
                imports = []
                def counted_import(name, *args, **kwargs):
                    if name == "simpler.buffer":
                        imports.append(name)
                    return original_import(name, *args, **kwargs)
                builtins.__import__ = counted_import

                import _task_interface
                assert imports == [], imports
                from simpler.buffer import mint_owner_instance_id, wrap_device_malloc
                from simpler.task_interface import DataType, Tensor
                backing = wrap_device_malloc(1, 64, mint_owner_instance_id(), 1)
                imports.clear()
                Tensor(backing.to_descriptor(), shapes=(1,), dtype=DataType.FLOAT32)
                assert imports == [], imports
                Tensor(backing, shapes=(1,), dtype=DataType.FLOAT32)
                assert len(imports) == 1, imports
                Tensor(backing, shapes=(2,), dtype=DataType.FLOAT32)
                assert len(imports) == 1, imports
                backing.close()
                """
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "nanobind: leaked" not in result.stderr


def _identity(oid=_OID, buffer_id=7, generation=2):
    return CanonicalIdentity(oid, buffer_id, generation)


def _vmm_shareable_body(device_id=0, shareable_handle=0x1111, mapping_bytes=64):
    return (
        int(device_id).to_bytes(4, "little", signed=True)
        + (0).to_bytes(4, "little")
        + int(shareable_handle).to_bytes(8, "little")
        + int(mapping_bytes).to_bytes(8, "little")
    )


def _legal_body(backend: BackendKind) -> bytes:
    """A body that satisfies ``backend``'s schema, so a rejection is attributable to something else."""
    if backend == BackendKind.POSIX_SHM:
        return b"psm_legal"
    if backend == BackendKind.REMOTE_SIDECAR:
        return b""
    if backend == BackendKind.VMM_SHAREABLE:
        return _vmm_shareable_body()
    return (0x1000).to_bytes(8, "little")  # the four address-bearing backends


def test_identity_rejects_bad_oid_width():
    with pytest.raises(ValueError):
        CanonicalIdentity(b"\x00" * (OWNER_INSTANCE_ID_BYTES + 1), 1, 1)


def test_identity_distinguishes_generation_and_incarnation():
    a = _identity()
    assert a != _identity(generation=a.generation + 1)  # ABA
    assert a != _identity(oid=bytes(range(1, 1 + OWNER_INSTANCE_ID_BYTES)))  # different incarnation
    assert a != _identity(buffer_id=a.buffer_id + 1)


def _descriptor_with_path_id(path_id: int) -> BufferDescriptor:
    return BufferDescriptor(
        identity=_identity(),
        address_space=AddressSpace.HOST,
        access=AccessMode.READWRITE,
        backend_kind=BackendKind.POSIX_SHM,
        nbytes=8,
        body=b"psm_diag",  # POSIX_SHM's body is the name a consumer opens
        owner_worker_path_id=path_id,
    )


def test_worker_path_is_diagnostic_and_survives_an_unknown_id():
    h = _descriptor_with_path_id(intern_worker_path("L4/L3[2]"))
    assert h.owner_worker_path == "L4/L3[2]"
    # An id minted in another process has no local text, and that is not an error.
    assert _descriptor_with_path_id(99_999).owner_worker_path == "<path#99999>"
    # The path takes no part in identity: two descriptors differing only by path are one backing.
    assert _descriptor_with_path_id(0).identity == h.identity


def test_descriptor_rejects_oversized_body():
    with pytest.raises(ValueError, match="body"):
        BufferDescriptor(
            identity=_identity(),
            address_space=AddressSpace.HOST,
            access=AccessMode.READWRITE,
            backend_kind=BackendKind.POSIX_SHM,
            nbytes=8,
            body=b"x" * 200,  # > DESC_MAX_BYTES
        )


def test_create_export_import_resolve_zero_copy():
    oid = mint_owner_instance_id()
    buffer = create_host_shared_buffer(nbytes=256, owner_instance_id=oid, buffer_id=1, owner_worker_path="L4")
    reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    try:
        assert buffer.backend_kind == BackendKind.POSIX_SHM
        imported = reg.materialize(buffer.to_descriptor())
        assert reg.require(buffer.identity).base == imported.base
        assert reg.materialize(buffer.to_descriptor()).base == imported.base  # map-once: same mapping
        assert imported.nbytes == 256
        owner_shm = buffer.shm
        consumer_shm = imported.shm
        assert owner_shm is not None
        assert consumer_shm is not None
        owner_buf = owner_shm.buf
        assert owner_buf is not None
        with owner_buf:
            consumer_buf = consumer_shm.buf
            assert consumer_buf is not None
            owner_buf[:4] = b"\xde\xad\xbe\xef"
            assert bytes(consumer_buf[:4]) == b"\xde\xad\xbe\xef"
    finally:
        reg.close()
        buffer.close()


def test_materialize_records_host_mechanism_and_capabilities():
    buffer = create_host_shared_buffer(nbytes=64, owner_instance_id=mint_owner_instance_id(), buffer_id=1)
    reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    try:
        imported = reg.materialize(buffer.to_descriptor())
        assert imported.profile is AdapterProfile.HOST_SHM_MAP
        assert imported.capabilities == capabilities_for_adapter(AdapterKind.DIRECT_MAP)
        assert BufferCapability.DIRECT_LOAD in imported.capabilities
        assert BufferCapability.DIRECT_STORE in imported.capabilities
    finally:
        reg.close()
        buffer.close()


def test_materialize_records_fork_and_device_mechanisms():
    data = ctypes.create_string_buffer(64)
    forked = wrap_fork_inherited(
        ctypes.addressof(data),
        len(data),
        mint_owner_instance_id(),
        buffer_id=1,
        backend_kind=BackendKind.FORK_SHM,
        access=AccessMode.READWRITE,
    )
    host_reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    assert host_reg.materialize(forked.to_descriptor()).profile is AdapterProfile.FORK_INHERITED_VA

    owner = mint_owner_instance_id()
    device = wrap_device_malloc(0xDEAD0000, 64, owner, buffer_id=2)
    chip_reg = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=owner))
    imported = chip_reg.materialize(device.to_descriptor())
    assert imported.profile is AdapterProfile.DEVICE_LOCAL
    assert imported.capabilities == capabilities_for_adapter(AdapterKind.DIRECT_MAP)


def test_capabilities_are_access_rights_not_adapter_names():
    direct = capabilities_for_adapter(AdapterKind.DIRECT_MAP)
    delegated = capabilities_for_adapter(AdapterKind.OWNER_DELEGATED_COPY)
    peer = capabilities_for_adapter(AdapterKind.DEVICE_PEER)
    assert delegated < direct
    assert BufferCapability.DIRECT_LOAD not in delegated
    assert BufferCapability.DEVICE_PEER_ACCESS in peer
    assert capabilities_for_adapter(AdapterKind.EXPLICIT_TRANSFER) == frozenset()
    assert capabilities_for_adapter("future-adapter") == frozenset()


def test_access_mode_narrows_what_the_mechanism_affords():
    # The mechanism sets the ceiling, the backing's own AccessMode lowers it. A mechanism that can
    # dereference both ways still grants no write right over a READ backing -- otherwise the
    # capability set would claim a direction MappedArg.buffer already refuses to hand out.
    direct = capabilities_for_adapter(AdapterKind.DIRECT_MAP)
    read_only = capabilities_for_adapter(AdapterKind.DIRECT_MAP, AccessMode.READ)
    write_only = capabilities_for_adapter(AdapterKind.DIRECT_MAP, AccessMode.WRITE)
    assert read_only == {BufferCapability.DIRECT_LOAD, BufferCapability.COPY_FROM}
    assert write_only == {BufferCapability.DIRECT_STORE, BufferCapability.COPY_TO}
    assert capabilities_for_adapter(AdapterKind.DIRECT_MAP, AccessMode.READWRITE) == direct


def test_a_read_only_fork_backing_grants_no_write_right():
    # FORK_COW is dereferenceable in the child, but a store there splits into a private copy the
    # owner never sees -- which is exactly what its READ access mode records.
    data = ctypes.create_string_buffer(64)
    cow = wrap_fork_inherited(
        ctypes.addressof(data),
        len(data),
        mint_owner_instance_id(),
        buffer_id=1,
        backend_kind=BackendKind.FORK_COW,
        access=AccessMode.READ,
    )
    reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    imported = reg.materialize(cow.to_descriptor())
    assert imported.profile is AdapterProfile.FORK_INHERITED_VA
    assert BufferCapability.DIRECT_LOAD in imported.capabilities
    assert BufferCapability.DIRECT_STORE not in imported.capabilities
    assert BufferCapability.COPY_TO not in imported.capabilities


def test_every_materialize_refusal_carries_a_region_access_reason_code():
    # Both evaluation moments of the capability judgment answer in one vocabulary, refusals
    # included: a caller can tell an endpoint-relation verdict from an unsupported backing without
    # parsing prose.
    oid = mint_owner_instance_id()
    host_reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    device = wrap_device_malloc(0xDEAD0000, 64, oid, buffer_id=1)
    with pytest.raises(ValueError, match=re.escape(RegionAccessReasonCode.UNSUPPORTED_ENDPOINT_RELATION.value)):
        host_reg.materialize(device.to_descriptor())

    sidecar = BufferDescriptor(
        identity=_identity(),
        address_space=AddressSpace.HOST,
        access=AccessMode.READWRITE,
        backend_kind=BackendKind.REMOTE_SIDECAR,
        nbytes=8,
    )
    with pytest.raises(ValueError, match=re.escape(RegionAccessReasonCode.UNSUPPORTED_BACKEND_KIND.value)):
        host_reg.materialize(sidecar)


def _delegating_host_context(owner: bytes) -> ImportContext:
    """A Worker: a host endpoint that owns ``owner``'s chip children, so it can delegate a copy."""
    return ImportContext(deployment=HOST_CPU, device_owner_instance_id=owner)


def test_a_device_backing_at_a_delegating_host_endpoint_is_reachable_not_refused():
    # Being unable to MAP a backing is not being unable to touch it. A Worker holds no device VA,
    # but it drives the mailbox of the chip that owns the allocation, so the copy rights are real.
    owner = mint_owner_instance_id()
    device = wrap_device_malloc(0xDEAD0000, 64, owner, buffer_id=1)

    kind, profile = select_adapter(device.to_descriptor(), _delegating_host_context(owner))
    assert (kind, profile) == (AdapterKind.OWNER_DELEGATED_COPY, AdapterProfile.OWNER_DEVICE_COPY)

    granted = capabilities_for_adapter(kind, device.access)
    assert BufferCapability.COPY_TO in granted and BufferCapability.COPY_FROM in granted
    assert BufferCapability.DIRECT_LOAD not in granted  # no address in this process to load from


def test_a_vmm_window_at_a_delegating_host_endpoint_matches_the_region_planner():
    # The planner already gives a host region consumer OWNER_DELEGATED_COPY/HOST_VMM_COPY
    # (`buffer_adapter_candidates`); the per-tensor moment must not disagree with it about the same
    # relation.
    owner = mint_owner_instance_id()
    window = wrap_vmm_window(0xBEEF0000, 4096, owner, buffer_id=2)
    assert select_adapter(window.to_descriptor(), _delegating_host_context(owner)) == (
        AdapterKind.OWNER_DELEGATED_COPY,
        AdapterProfile.HOST_VMM_COPY,
    )


def test_materialize_refuses_a_delegated_mechanism_for_having_no_address():
    # `materialize` returns a mapping, so it narrows the judgment to the mechanisms that produce
    # one -- and its refusal names the mechanism that DOES reach the backing, rather than reporting
    # no relation. That distinction is the whole point: the endpoint may touch this backing, just
    # not by holding an address to it.
    owner = mint_owner_instance_id()
    device = wrap_device_malloc(0xDEAD0000, 64, owner, buffer_id=1)
    reg = ImportRegistry(_delegating_host_context(owner))
    with pytest.raises(ValueError, match=re.escape(RegionAccessReasonCode.NO_IMPLEMENTED_DIRECT_MAP_PROBE.value)):
        reg.materialize(device.to_descriptor())
    with pytest.raises(ValueError, match="OWNER_DELEGATED_COPY"):
        reg.materialize(device.to_descriptor())


def test_a_host_endpoint_with_no_delegation_channel_still_has_no_relation():
    # A SUB child is the other host endpoint: it cannot map a device backing and owns no chip that
    # could copy for it, so there is genuinely no mechanism -- distinct from the Worker's case.
    owner = mint_owner_instance_id()
    device = wrap_device_malloc(0xDEAD0000, 64, owner, buffer_id=1)
    with pytest.raises(ValueError, match=re.escape(RegionAccessReasonCode.UNSUPPORTED_ENDPOINT_RELATION.value)):
        select_adapter(device.to_descriptor(), ImportContext(deployment=HOST_CPU))
    # Nor a different Worker's device backing, even for an endpoint that can delegate to its own.
    with pytest.raises(ValueError, match=re.escape(RegionAccessReasonCode.UNSUPPORTED_ENDPOINT_RELATION.value)):
        select_adapter(device.to_descriptor(), _delegating_host_context(mint_owner_instance_id()))


def test_a_mappable_backing_still_maps_once_and_carries_the_direct_rights():
    # The mapping subset is unchanged by the judgment being able to name non-mapping mechanisms:
    # a host shm backing still resolves to one cached mapping with the direct-map rights.
    buffer = create_host_shared_buffer(nbytes=64, owner_instance_id=mint_owner_instance_id(), buffer_id=1)
    reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    try:
        kind, profile = select_adapter(buffer.to_descriptor(), ImportContext(deployment=HOST_CPU))
        assert (kind, profile) == (AdapterKind.DIRECT_MAP, AdapterProfile.HOST_SHM_MAP)
        imported = reg.materialize(buffer.to_descriptor())
        assert imported.capabilities == capabilities_for_adapter(AdapterKind.DIRECT_MAP, buffer.access)
        assert reg.materialize(buffer.to_descriptor()) is imported  # map-once
    finally:
        reg.close()
        buffer.close()


def test_require_distinguishes_missing_and_insufficient_capabilities():
    buffer = create_host_shared_buffer(nbytes=64, owner_instance_id=mint_owner_instance_id(), buffer_id=1)
    reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    try:
        with pytest.raises(KeyError):
            reg.require(buffer.identity, BufferCapability.COPY_TO)
        reg.materialize(buffer.to_descriptor())
        assert reg.require(buffer.identity, BufferCapability.COPY_TO).identity == buffer.identity
        with pytest.raises(ValueError, match="DEVICE_PEER_ACCESS"):
            reg.require(buffer.identity, BufferCapability.DEVICE_PEER_ACCESS)
    finally:
        reg.close()
        buffer.close()


def test_close_unlinks_even_when_shm_close_raises():
    # A close() failure must not skip owner unlink: the shm's named backing is the actual leak risk,
    # not the local close() call, so unlink must run regardless of whether close() itself succeeded.
    buffer = create_host_shared_buffer(nbytes=64, owner_instance_id=mint_owner_instance_id(), buffer_id=1)
    shm = buffer.shm
    assert shm is not None
    with (
        patch.object(shm, "close", side_effect=OSError("injected close failure")),
        patch.object(shm, "unlink") as unlink,
    ):
        with pytest.raises(OSError, match="injected close failure"):
            buffer.close()
        unlink.assert_called_once()
    assert buffer.closed
    shm.unlink()  # the mock above swallowed the real unlink; do it for real so the test leaves no /dev/shm litter


def test_close_retries_the_unlink_that_failed():
    # The named backing is what outlives the process, so an unlink that fails must stay pending: the
    # cleanup journal keeps a failed buffer's registry entry precisely so close() runs again, and a
    # retry that returns without re-attempting the unlink leaves the name in /dev/shm forever.
    buffer = create_host_shared_buffer(nbytes=64, owner_instance_id=mint_owner_instance_id(), buffer_id=1)
    shm = buffer.shm
    assert shm is not None
    name = shm.name
    with patch.object(shm, "unlink", side_effect=OSError("injected unlink failure")) as unlink:
        with pytest.raises(OSError, match="injected unlink failure"):
            buffer.close()
        unlink.assert_called_once()
    assert buffer.closed  # the derivation gate shuts on the first attempt, successful release or not
    assert not buffer.unlinked
    buffer.close()
    assert buffer.unlinked
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=name)


def test_close_does_not_unlink_twice_after_a_failed_close():
    # The retry above must not re-run an unlink that already succeeded: a close() failure leaves the
    # name already removed by the finally, so a second unlink would raise FileNotFoundError over a
    # backing that is simply gone -- turning a recoverable state into a permanent error.
    buffer = create_host_shared_buffer(nbytes=64, owner_instance_id=mint_owner_instance_id(), buffer_id=1)
    shm = buffer.shm
    assert shm is not None
    with patch.object(shm, "close", side_effect=OSError("injected close failure")):
        with pytest.raises(OSError, match="injected close failure"):
            buffer.close()
    assert buffer.unlinked
    buffer.close()  # the retry: closes the mapping for real, and leaves the unlink alone
    assert buffer.shm is None


def test_closed_buffer_refuses_to_derive_a_tensor():
    # A released Buffer's identity may already be unlinked, so deriving a Tensor from it would embed
    # a descriptor for memory that no longer exists.
    buffer = create_host_shared_buffer(nbytes=64, owner_instance_id=mint_owner_instance_id(), buffer_id=1)
    buffer.close()
    assert buffer.closed
    with pytest.raises(ValueError, match="released buffer"):
        buffer.to_descriptor()
    with pytest.raises(ValueError, match="released buffer"):
        buffer.tensor(shapes=(16,), dtype=DataType.FLOAT32)


def test_default_strides_are_row_major():
    # `buffer.tensor(shape, dtype)` names the whole backing contiguously: strides[i] = prod(shapes[i+1:]).
    buffer = create_host_shared_buffer(nbytes=96, owner_instance_id=mint_owner_instance_id(), buffer_id=1)
    assert buffer.tensor(shapes=(2, 3, 4), dtype=DataType.FLOAT32).strides == (12, 4, 1)
    assert buffer.tensor(shapes=(24,), dtype=DataType.FLOAT32).strides == (1,)


def test_contiguous_and_sliced_64bit_strides_beyond_4gib():
    # Strides are u64 wire fields, so contiguous views whose outer stride exceeds 2^32 - 1
    # (e.g. a packed uint8 KV cache pool with >4 GiB per source slice) are represented exactly.
    pages = 300_000
    source_stride = pages * 64 * 288  # 5,529,600,000 > UINT32_MAX
    assert source_stride > (1 << 32) - 1
    buffer = wrap_device_malloc(0x1000, 5 * source_stride, mint_owner_instance_id(), 1, "L3")
    full = buffer.tensor(shapes=(5, pages, 64, 1, 288), dtype=DataType.UINT8)
    assert full.strides == (source_stride, 64 * 288, 288, 288, 1)
    assert full[2].byte_offset == 2 * source_stride
    assert full[2].shapes == (pages, 64, 1, 288)
    assert full[::2].strides == (2 * source_stride, 64 * 288, 288, 288, 1)

    # A suffix product that does not fit in u64 still fails fast instead of wrapping.
    huge_buffer = wrap_device_malloc(0x1000, (1 << 63), mint_owner_instance_id(), 2, "L3")
    with pytest.raises(ValueError, match="stride does not fit in uint64"):
        huge_buffer.tensor(shapes=(2, 1 << 31, 1 << 31, 1 << 3), dtype=DataType.UINT8)


def test_shapes_accepts_any_iterable():
    # `Buffer.tensor` took `tuple(shapes)` before the view moved into the binding; a generator or a
    # view object is still a shape a caller can hand it.
    buffer = create_host_shared_buffer(nbytes=96, owner_instance_id=mint_owner_instance_id(), buffer_id=1)
    expected = buffer.tensor(shapes=(2, 3, 4), dtype=DataType.FLOAT32)
    assert buffer.tensor(shapes=(d for d in (2, 3, 4)), dtype=DataType.FLOAT32) == expected
    assert buffer.tensor(shapes={2: None, 3: None, 4: None}.keys(), dtype=DataType.FLOAT32) == expected
    with pytest.raises(TypeError, match="shapes must be a sequence"):
        buffer.tensor(shapes=3, dtype=DataType.FLOAT32)  # pyright: ignore[reportArgumentType] -- unchecked caller


def test_an_unfrozen_buffer_derives_a_fresh_descriptor_every_time():
    # The provenance guard compares a Tensor's embedded descriptor against the registry snapshot's,
    # so a handle a caller can still reach has to keep reporting the fields it currently holds.
    buffer = wrap_device_malloc(0x1000, 64, mint_owner_instance_id(), 1, "L3")
    assert buffer.to_descriptor().nbytes == 64
    buffer.nbytes = 128
    assert buffer.to_descriptor().nbytes == 128


def test_a_frozen_buffer_answers_from_the_descriptor_it_froze():
    buffer = wrap_device_malloc(0x1000, 64, mint_owner_instance_id(), 1, "L3")
    buffer.freeze_descriptor()
    first = buffer.to_descriptor()
    assert buffer.to_descriptor() is first
    # Freezing is for a snapshot no one else holds; a change after it does not reach the descriptor.
    buffer.nbytes = 128
    assert buffer.to_descriptor().nbytes == 64


def test_a_frozen_buffer_still_refuses_to_derive_once_released():
    buffer = create_host_shared_buffer(nbytes=64, owner_instance_id=mint_owner_instance_id(), buffer_id=1)
    buffer.freeze_descriptor()
    buffer.close()
    with pytest.raises(ValueError, match="released buffer"):
        buffer.to_descriptor()


def test_replacing_a_buffer_does_not_carry_the_frozen_descriptor():
    # `Worker._record_device_alloc` freezes the copy, not the caller's handle; a copy that inherited
    # the freeze would hide a later change to the field it was taken from.
    buffer = wrap_device_malloc(0x1000, 64, mint_owner_instance_id(), 1, "L3")
    buffer.freeze_descriptor()
    copy = replace(buffer)
    assert copy._descriptor is None  # noqa: SLF001
    copy.nbytes = 128
    assert copy.to_descriptor().nbytes == 128


def test_resolve_unregistered_raises():
    reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    with pytest.raises(KeyError):
        reg.require(_identity())


def test_unregister_drops_a_materialized_mapping():
    oid = mint_owner_instance_id()
    buffer = create_host_shared_buffer(nbytes=64, owner_instance_id=oid, buffer_id=1)
    reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    try:
        reg.materialize(buffer.to_descriptor())
        reg.unregister(buffer.identity)
        with pytest.raises(KeyError):
            reg.require(buffer.identity)
        # Re-materializing after unregister must re-open the shm fresh, not fail or hit a stale
        # cache entry — the same identity mapped, closed, and mapped again.
        reg.materialize(buffer.to_descriptor())
    finally:
        reg.close()
        buffer.close()


def test_unregister_is_a_no_op_for_an_identity_never_materialized():
    reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    reg.unregister(_identity())  # must not raise


def test_unregister_keeps_a_mapping_it_could_not_close():
    # shm.close() raises BufferError while a consumer still holds a memoryview derived from the
    # mapping. An entry dropped at that point names a mapping nothing can reach again, so this
    # endpoint's close() could never retry it -- the entry has to survive the failure.
    oid = mint_owner_instance_id()
    buffer = create_host_shared_buffer(nbytes=64, owner_instance_id=oid, buffer_id=1)
    reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    try:
        imported = reg.materialize(buffer.to_descriptor())
        assert imported.shm is not None
        with patch.object(imported.shm, "close", side_effect=BufferError("cannot close exported pointers exist")):
            with pytest.raises(BufferError):
                reg.unregister(buffer.identity)
        assert reg.require(buffer.identity) is imported
        reg.unregister(buffer.identity)  # the retry, once the view is gone
        with pytest.raises(KeyError):
            reg.require(buffer.identity)
    finally:
        reg.close()
        buffer.close()


def test_close_attempts_every_mapping_and_reports_the_first_failure():
    # One endpoint holding an exported view must not strand the mappings behind it in iteration
    # order: every mapping is attempted, the ones that closed are dropped, and the caller still
    # learns about the leak instead of seeing a silent success.
    oid = mint_owner_instance_id()
    first = create_host_shared_buffer(nbytes=64, owner_instance_id=oid, buffer_id=1)
    second = create_host_shared_buffer(nbytes=64, owner_instance_id=oid, buffer_id=2)
    reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    try:
        imported_first = reg.materialize(first.to_descriptor())
        imported_second = reg.materialize(second.to_descriptor())
        assert imported_first.shm is not None
        assert imported_second.shm is not None
        with (
            patch.object(imported_first.shm, "close", side_effect=BufferError("injected close failure")),
            patch.object(imported_second.shm, "close") as second_close,
        ):
            with pytest.raises(BufferError, match="injected close failure"):
                reg.close()
            second_close.assert_called_once()
        assert reg.require(first.identity) is imported_first  # the one that failed is kept
        with pytest.raises(KeyError):
            reg.require(second.identity)
    finally:
        first.close()
        second.close()


def test_materialize_after_release_says_the_owner_released_it():
    # A missing shm name is the expected shape of "this identity was released", and the bare
    # FileNotFoundError the OS raises names only /psm_xxxx -- which identity, and why it is gone,
    # are exactly what the reader needs.
    oid = mint_owner_instance_id()
    buffer = create_host_shared_buffer(nbytes=64, owner_instance_id=oid, buffer_id=1)
    descriptor = buffer.to_descriptor()
    buffer.close()
    reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    with pytest.raises(FileNotFoundError, match="released the buffer"):
        reg.materialize(descriptor)


def test_tensor_full_view_is_contiguous():
    oid = mint_owner_instance_id()
    h = create_host_shared_buffer(nbytes=1024, owner_instance_id=oid, buffer_id=1)
    try:
        # buffer.tensor(shape, dtype) is a contiguous full view: row-major strides, zero offset.
        v = h.tensor(shapes=(4, 8), dtype=DataType.FLOAT32)
        assert v.shapes == (4, 8)
        assert v.strides == (8, 1)
        assert v.ndims == 2
        assert v.byte_offset == 0
        # An explicit stride is carried verbatim; a singleton dim is never normalized away.
        strided = h.tensor(shapes=(4, 1), dtype=DataType.FLOAT32, strides=(8, 3))
        assert strided.strides == (8, 3)
    finally:
        h.close()


def test_re_export_preserves_identity_same_backing_no_map():
    # Frozen model §5/§8: canonical identity is invariant across every edge. Re-exporting an L4-owned
    # backing for forwarding keeps the SOURCE identity (owner_instance_id / path / buffer_id /
    # generation) and the same backing, only stripping the mapping.
    l4 = mint_owner_instance_id()
    src = create_host_shared_buffer(64, l4, buffer_id=7, owner_worker_path="L4")
    try:
        sdesc = src.to_descriptor()
        hp = re_export(sdesc)
        assert hp.identity == src.identity  # identity invariant across the edge
        assert hp.backend_kind == BackendKind.POSIX_SHM
        assert hp.body == sdesc.body and hp.nbytes == 64  # same backing
        assert hp.shm is None and hp.base == 0  # no map (lazy — a compute leaf maps)
        # a tensor built from H' carries the source identity + the same shm body, so L2 can materialize it
        r = hp.tensor(shapes=(16,), dtype=DataType.FLOAT32)
        assert r.buffer.identity == src.identity
        assert r.buffer.body == sdesc.body
    finally:
        src.close()


def test_device_malloc_wrap_materialize():
    # A device pointer (from a device allocation) wrapped as DEVICE_MALLOC: materializes to the pointer with
    # no map, address_space DEVICE (-> a child_memory Tensor).
    oid = mint_owner_instance_id()
    h = wrap_device_malloc(0xDEAD0000, 4096, oid, buffer_id=3, owner_worker_path="L3")
    assert h.backend_kind == BackendKind.DEVICE_MALLOC
    assert h.address_space == AddressSpace.DEVICE
    assert h.shm is None and h.base == 0xDEAD0000
    reg = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=oid))
    imp = reg.materialize(h.to_descriptor())
    assert imp.base == 0xDEAD0000
    assert imp.address_space == AddressSpace.DEVICE
    assert imp.shm is None


def test_materialize_args_scopes_the_returned_map_to_this_calls_tensors():
    # materialize_args must not hand back an endpoint's entire materialize-once history — only the
    # identities the tensors in THIS call touched. A dispatch that reuses a registry across many
    # tasks (the real chip/L2-leaf usage) would otherwise pay O(every identity ever seen) per call.
    import simpler.task_interface as ti  # noqa: PLC0415

    oid = mint_owner_instance_id()
    reg = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=oid))
    h1 = wrap_device_malloc(0xDEAD0000, 4096, oid, buffer_id=1)
    h2 = wrap_device_malloc(0xBEEF0000, 4096, oid, buffer_id=2)

    args1 = ti.TaskArgs()
    args1.add_tensor(h1.tensor(shapes=(16,), dtype=DataType.FLOAT32))
    resolved1 = reg.materialize_args(args1)
    assert resolved1 == [(h1.base, int(AddressSpace.DEVICE), int(TensorTransfer.NONE))]

    args2 = ti.TaskArgs()
    args2.add_tensor(h2.tensor(shapes=(16,), dtype=DataType.FLOAT32))
    resolved2 = reg.materialize_args(args2)
    # h1 is still live in the registry's own history (map-once), but this call's args never
    # referenced it, so it must not appear in this call's returned map.
    assert resolved2 == [(h2.base, int(AddressSpace.DEVICE), int(TensorTransfer.NONE))]


def test_materialize_args_revalidates_each_generation_at_the_same_address():
    oid = mint_owner_instance_id()
    reg = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=oid))
    first = wrap_device_malloc(0x1000, 256, oid, buffer_id=1)
    replacement = wrap_device_malloc(0x1000, 256, oid, buffer_id=1, generation=2)
    conflict = wrap_device_malloc(0x3000, 256, oid, buffer_id=1, generation=2)

    def bind(buffer):
        args = TaskArgs()
        args.add_tensor(first.tensor((4,), DataType.FLOAT32))
        args.add_tensor(buffer.tensor((1,), DataType.FLOAT32))
        return reg.materialize_args(args)

    try:
        original = bind(first)
        assert bind(replacement) == original
        assert reg.require(first.identity) is not reg.require(replacement.identity)
        with pytest.raises(ValueError, match="different descriptor"):
            bind(conflict)
        reg.unregister(replacement.identity)
        with pytest.raises(KeyError):
            reg.require(replacement.identity)
        assert bind(replacement) == original
    finally:
        reg.close()


def test_materialize_args_uses_the_current_mapping():
    oid = mint_owner_instance_id()
    reg = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=oid))
    first = wrap_device_malloc(0x1000, 256, oid, buffer_id=1)
    second = wrap_device_malloc(0x2000, 256, oid, buffer_id=2)
    args = TaskArgs()
    args.add_tensor(first.tensor((4,), DataType.FLOAT32))
    args.add_tensor(second.tensor((4,), DataType.FLOAT32))
    original = reg.materialize_args(args)
    current = reg._by_identity[first.identity]
    reg._by_identity[first.identity] = replace(current, base=0x3000)

    resolved = reg.materialize_args(args)

    assert resolved == [(0x3000, int(AddressSpace.DEVICE), int(TensorTransfer.NONE)), original[1]]
    reg.close()


def test_concurrent_first_import_shares_one_live_mapping_until_unregister(monkeypatch):
    reg = ImportRegistry(ImportContext(deployment=DEVICE_AICPU))
    lock = reg._lock
    mapping = threading.Event()
    contended = threading.Event()
    resolve = buffer_mod._RESOLVERS[AdapterProfile.HOST_SHM_MAP]
    bases = []

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                contended.set()
                lock.acquire()

        def __exit__(self, *_):
            lock.release()

    def map_shared(desc):
        base, shm = resolve(desc)
        bases.append(base)
        if len(bases) == 1:
            mapping.set()
            assert contended.wait(5), "second import did not contend before publication"
        return base, shm

    monkeypatch.setattr(reg, "_lock", ObservedLock())
    monkeypatch.setitem(buffer_mod._RESOLVERS, AdapterProfile.HOST_SHM_MAP, map_shared)
    host = create_host_shared_buffer(64, mint_owner_instance_id(), buffer_id=1)
    try:
        args = TaskArgs()
        for offset in (0, 16):
            args.add_tensor(host.tensor((4,), DataType.FLOAT32, byte_offset=offset), transfer=TensorTransfer.H2D)
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(reg.materialize_args, args)
            assert mapping.wait(5)
            second = reg.materialize_args(args)
            assert first.result(timeout=5) == second == reg.materialize_args(args)
        assert bases == [reg.require(host.identity).base]
        assert [entry[0] for entry in second] == [bases[0]] * 2

        reg.unregister(host.identity)
        remapped = reg.materialize_args(args)
        assert len(bases) == 2 and bases[1] == reg.require(host.identity).base
        assert [entry[0] for entry in remapped] == [bases[1]] * 2
    finally:
        reg.close()
        host.close()


def test_materialize_remote_sidecar_rejected():
    desc = BufferDescriptor(
        identity=_identity(),
        address_space=AddressSpace.HOST,
        access=AccessMode.READWRITE,
        backend_kind=BackendKind.REMOTE_SIDECAR,
        nbytes=8,
    )
    reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    with pytest.raises(ValueError, match="REMOTE_SIDECAR"):
        reg.materialize(desc)


# --- map-once is a cache, not a trust boundary ------------------------------------------------


def _device_descriptor(oid: bytes, buffer_id: int, nbytes: int, ptr: int = 0xDEAD0000) -> BufferDescriptor:
    return wrap_device_malloc(ptr, nbytes, oid, buffer_id=buffer_id).to_descriptor()


def test_materialize_rejects_a_conflicting_descriptor_for_a_live_identity():
    # Identity says WHICH allocation, not how big it is or how to reach it. A second descriptor
    # carrying the same identity and a different nbytes describes something the existing mapping is
    # not, so returning that mapping would hand back a base under a size nothing stands behind.
    oid = mint_owner_instance_id()
    reg = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=oid))
    first = reg.materialize(_device_descriptor(oid, 1, nbytes=4096))

    for conflicting in (
        _device_descriptor(oid, 1, nbytes=8192),  # same identity, bigger claim
        _device_descriptor(oid, 1, nbytes=4096, ptr=0xBEEF0000),  # same identity, other backing
    ):
        with pytest.raises(ValueError, match="different descriptor"):
            reg.materialize(conflicting)

    # The mapping already handed out survives: callers may hold addresses into it, so the conflict
    # is refused rather than resolved by replacing it.
    assert reg.require(first.identity) is first
    assert reg.materialize(_device_descriptor(oid, 1, nbytes=4096)) is first


def test_conflict_error_names_only_the_fields_that_differ():
    # A whole repr of both descriptors would carry a 32-byte body twice for what is usually a
    # one-field disagreement, and leave the reader to diff them by eye.
    oid = mint_owner_instance_id()
    reg = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=oid))
    reg.materialize(_device_descriptor(oid, 1, nbytes=4096))
    with pytest.raises(ValueError) as excinfo:
        reg.materialize(_device_descriptor(oid, 1, nbytes=8192))
    message = str(excinfo.value)
    assert "nbytes: 4096 -> 8192" in message
    assert "backend_kind" not in message  # unchanged fields stay out of it


def test_materialize_rejects_an_shm_object_shorter_than_its_descriptor():
    # Every view bound check is `byte_offset + extent <= nbytes`, so an unverified nbytes makes all
    # of them vacuous. The object's real size is the one thing here the owner cannot overstate.
    oid = mint_owner_instance_id()
    buffer = create_host_shared_buffer(nbytes=128, owner_instance_id=oid, buffer_id=1)
    reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    try:
        honest = buffer.to_descriptor()
        assert reg.materialize(honest).nbytes == 128  # the truthful one maps

        overstated = BufferDescriptor(
            identity=CanonicalIdentity(oid, 2, 1),  # a fresh identity, so this is not the conflict path
            address_space=AddressSpace.HOST,
            access=AccessMode.READWRITE,
            backend_kind=BackendKind.POSIX_SHM,
            nbytes=1 << 20,
            body=honest.body,  # the same 128-byte object
        )
        with pytest.raises(ValueError, match="short of the"):
            reg.materialize(overstated)
    finally:
        reg.close()
        buffer.close()


def test_posix_shm_mapping_keeps_backing_view():
    backing = create_host_shared_buffer(64, mint_owner_instance_id(), 1)
    registry = ImportRegistry(ImportContext(deployment=HOST_CPU))
    try:
        descriptor = BufferDescriptor(
            identity=backing.identity,
            address_space=AddressSpace.HOST,
            access=AccessMode.READWRITE,
            backend_kind=BackendKind.POSIX_SHM,
            nbytes=16,
            body=backing.to_descriptor().body,
        )
        imported = registry.materialize(descriptor)
        assert imported.shm is not None and imported.shm.buf is not None
        arg = MappedArg(imported, 4, (3,), (1,), DataType.INT32.value, TensorArgType.INPUT)
        with arg.buffer as view:
            assert len(view) == len(imported.shm.buf) - arg.byte_offset
    finally:
        registry.close()
        backing.close()


def test_imported_windows_share_mapping_but_keep_their_own_bounds_and_access():
    backing = create_host_shared_buffer(8, mint_owner_instance_id(), 1)
    registry = ImportRegistry(ImportContext(deployment=HOST_CPU))

    def window(start, access):
        return BufferDescriptor(
            backing.identity,
            AddressSpace.HOST,
            access,
            BackendKind.POSIX_SHM_WINDOW,
            4,
            backing.body + start.to_bytes(8, "little"),
        )

    try:
        with backing.host_view() as data:
            data[:] = b"abcdefgh"
        with pytest.raises(ValueError, match="short of"):
            registry.materialize(window(5, AccessMode.READ))
        reader = registry.materialize(window(2, AccessMode.READ))
        writer = registry.materialize(window(3, AccessMode.WRITE))
        assert reader.shm is writer.shm
        assert BufferCapability.DIRECT_STORE not in reader.capabilities
        assert BufferCapability.DIRECT_LOAD not in writer.capabilities
        with MappedArg(writer, 0, (4,), (1,), DataType.UINT8.value, TensorArgType.OUTPUT_EXISTING).buffer as output:
            output[:] = b"WXYZ"
        with MappedArg(reader, 0, (4,), (1,), DataType.UINT8.value, TensorArgType.INPUT).buffer as view:
            assert view.readonly and bytes(view) == b"cWXY"
        with pytest.raises(ValueError, match="short of"):
            registry.materialize(window(5, AccessMode.WRITE))
    finally:
        registry.close()
        backing.close()


def test_owner_instance_ids_are_distinct():
    ids = {mint_owner_instance_id() for _ in range(64)}
    assert len(ids) == 64
    assert all(len(i) == OWNER_INSTANCE_ID_BYTES for i in ids)


@pytest.mark.parametrize(
    "space,backend",
    [
        (AddressSpace.HOST, BackendKind.VMM_WINDOW),
        (AddressSpace.HOST, BackendKind.DEVICE_MALLOC),
        (AddressSpace.HOST, BackendKind.VMM_SHAREABLE),
        (AddressSpace.DEVICE, BackendKind.FORK_SHM),
        (AddressSpace.DEVICE, BackendKind.POSIX_SHM),
    ],
)
def test_descriptor_rejects_bad_capability_combo(space, backend):
    # §4.1 capability matrix: an unsupported address_space×backend_kind fails at construction (before
    # dispatch, before it can ride the wire). The body is a legal one for the backend, so the
    # rejection is attributable to the combination and not to the body schema.
    with pytest.raises(ValueError, match="capability"):
        BufferDescriptor(
            identity=_identity(),
            address_space=space,
            access=AccessMode.READWRITE,
            backend_kind=backend,
            nbytes=64,
            body=_legal_body(backend),
        )


def test_descriptor_accepts_legal_combos():
    for space, backend in [
        (AddressSpace.HOST, BackendKind.FORK_SHM),
        (AddressSpace.HOST, BackendKind.POSIX_SHM),
        (AddressSpace.DEVICE, BackendKind.VMM_WINDOW),
        (AddressSpace.DEVICE, BackendKind.DEVICE_MALLOC),
        (AddressSpace.DEVICE, BackendKind.VMM_SHAREABLE),
        (AddressSpace.HOST, BackendKind.REMOTE_SIDECAR),
        (AddressSpace.DEVICE, BackendKind.REMOTE_SIDECAR),
    ]:
        BufferDescriptor(_identity(), space, AccessMode.READWRITE, backend, 64, _legal_body(backend))


# --- G2: the body must fit the reading its backend_kind implies --------------------------------
#
# The exhaustive per-backend cases live in tests/ut/cpp/common/task_interface/test_buffer.cpp, which can build the
# malformed bytes Python cannot (a body_len that disagrees with the body, a non-zero reserved tail).
# What is checked here is that the gate is reachable from construction.


def test_construction_rejects_an_address_body_that_is_not_eight_bytes():
    # A short body reads as a truncated pointer with nothing to distinguish it from a real one.
    for bad in (b"", b"\x00\x01\x02", b"\x00" * 7, b"\x00" * 9):
        with pytest.raises(ValueError, match="exactly 8 bytes"):
            BufferDescriptor(_identity(), AddressSpace.DEVICE, AccessMode.READWRITE, BackendKind.DEVICE_MALLOC, 64, bad)


def test_construction_rejects_a_null_address_body():
    # Nothing is mapped or allocated at 0, so a zero base is an unfilled body, not a location.
    with pytest.raises(ValueError, match="null base"):
        BufferDescriptor(
            _identity(), AddressSpace.DEVICE, AccessMode.READWRITE, BackendKind.DEVICE_MALLOC, 64, b"\x00" * 8
        )


def test_construction_rejects_a_shm_name_outside_printable_ascii():
    # The name is decoded as UTF-8 before the shm open, so the wire schema restricts it to a UTF-8
    # subset: bytes that pass validation always decode. A NUL would additionally truncate the name
    # at the first C API it reaches, letting two distinct names open one object.
    for bad in (b"psm\x00abc", b"psm abc", b"psm/abc", b"psm\xffabc", b"psm\x7fabc"):
        with pytest.raises(ValueError, match="printable ASCII"):
            BufferDescriptor(_identity(), AddressSpace.HOST, AccessMode.READWRITE, BackendKind.POSIX_SHM, 64, bad)


def test_construction_rejects_a_remote_sidecar_body():
    # The authoritative descriptor rides in the per-task sidecar; a body here is a second source of
    # truth that nothing reads.
    with pytest.raises(ValueError, match="no body"):
        BufferDescriptor(
            _identity(), AddressSpace.HOST, AccessMode.READWRITE, BackendKind.REMOTE_SIDECAR, 64, b"\x01" * 8
        )


# --- the shared validator, on the paths Python can reach --------------------------------------
#
# `validate_tensor` guards two boundaries: construction (here) and blob decode, which after the wire
# flip is `TaskArgsView::tensors(i)` in task_args.h. Both are C++, and Python has no way to turn
# bytes into a Tensor at all — so the malformed-bytes cases (bad magic, unknown backend tag,
# generation 0, body_len past the array, a view that does not fit) are exercised where they can be
# built: tests/ut/cpp/common/task_interface/test_buffer.cpp. What is reachable from here is the construction gate.


def test_construction_rejects_a_view_past_the_backing():
    h = create_host_shared_buffer(64, mint_owner_instance_id(), buffer_id=1)
    try:
        h.tensor(shapes=(16,), dtype=DataType.FLOAT32)  # exactly 64 B: fits
        with pytest.raises(ValueError, match="past the backing"):
            h.tensor(shapes=(17,), dtype=DataType.FLOAT32)
        with pytest.raises(ValueError, match="past the backing"):
            h.tensor(shapes=(16,), dtype=DataType.FLOAT32, byte_offset=4)
    finally:
        h.close()


def test_construction_rejects_a_zero_stride():
    # strides are element strides and strictly > 0: broadcast and negative step are unsupported, and
    # a 0 would make two coordinates alias without the overlap map ever seeing it.
    h = create_host_shared_buffer(256, mint_owner_instance_id(), buffer_id=1)
    try:
        with pytest.raises(ValueError, match="stride"):
            h.tensor(shapes=(4, 8), dtype=DataType.FLOAT32, strides=(8, 0))
    finally:
        h.close()


def test_construction_rejects_an_extent_that_overflows():
    # shapes/strides are u32 each, so one (shape-1)*stride product alone approaches 2^64. An extent
    # summed without saturation wraps to a small value and the view passes as "in bounds" while
    # really spanning exabytes — reachable straight from here.
    h = create_host_shared_buffer(64, mint_owner_instance_id(), buffer_id=1)
    try:
        with pytest.raises(ValueError, match="overflows 64 bits"):
            h.tensor(shapes=(2147483649,), dtype=DataType.FLOAT32, strides=(2147483648,))
    finally:
        h.close()


def test_fork_backend_is_stated_not_inferred_from_access():
    # FORK_SHM and FORK_COW are opposite kernel write semantics, so the caller states which mmap it
    # holds; deriving it from `access` makes a read-only MAP_SHARED backing inexpressible.
    oid = mint_owner_instance_id()
    shared_ro = wrap_fork_inherited(
        0x1000, 64, oid, buffer_id=1, access=AccessMode.READ, backend_kind=BackendKind.FORK_SHM
    )
    assert shared_ro.backend_kind == BackendKind.FORK_SHM
    assert shared_ro.to_descriptor().access == AccessMode.READ

    cow = wrap_fork_inherited(0x1000, 64, oid, buffer_id=2)  # the safe default pair
    assert cow.backend_kind == BackendKind.FORK_COW
    assert cow.base == 0x1000

    # A write grant over copy-on-write would be silently unobservable by the owner, so the
    # descriptor's validator refuses it rather than letting the pair exist.
    bad = wrap_fork_inherited(
        0x1000, 64, oid, buffer_id=3, access=AccessMode.READWRITE, backend_kind=BackendKind.FORK_COW
    )
    with pytest.raises(ValueError, match="FORK_COW"):
        bad.to_descriptor()


def test_mapped_arg_buffer_is_read_only_for_a_read_access_descriptor():
    # FORK_COW's whole contract is that a write is invisible to the owner (copy-on-write splits the
    # page privately), so `MappedArg.buffer` must not hand back a writable view for it. `.cast("B")`
    # is what makes the write attempt itself meaningful: the raw `<c` format memoryview this property
    # returns for a ctypes-backed mapping does not support slice assignment at all (readonly or not),
    # so asserting through the native format would prove nothing about the readonly flag specifically.
    data = bytearray(16)
    addr = ctypes.addressof((ctypes.c_char * 16).from_buffer(data))
    oid = mint_owner_instance_id()
    buf = wrap_fork_inherited(addr, 16, oid, buffer_id=1)  # default: access=READ, backend=FORK_COW
    reg = ImportRegistry(ImportContext(deployment=HOST_CPU))
    imported = reg.materialize(buf.to_descriptor())
    arg = MappedArg(imported, byte_offset=0, shapes=(16,), strides=(1,), dtype=DataType.UINT8, tag=TensorArgType.INPUT)

    view = arg.buffer
    assert view.readonly
    with pytest.raises(TypeError):
        view.cast("B")[0:4] = b"\x01\x02\x03\x04"


def test_backend_kind_vmm_shareable_is_six_and_existing_values_stay_frozen():
    assert int(BackendKind.FORK_SHM) == 0
    assert int(BackendKind.POSIX_SHM) == 1
    assert int(BackendKind.VMM_WINDOW) == 2
    assert int(BackendKind.REMOTE_SIDECAR) == 3
    assert int(BackendKind.DEVICE_MALLOC) == 4
    assert int(BackendKind.FORK_COW) == 5
    assert int(BackendKind.VMM_SHAREABLE) == 6


def _vmm_shareable_descriptor(*, nbytes=64, body=None, access=AccessMode.READWRITE):
    return BufferDescriptor(
        identity=_identity(),
        address_space=AddressSpace.DEVICE,
        access=access,
        backend_kind=BackendKind.VMM_SHAREABLE,
        nbytes=nbytes,
        body=_vmm_shareable_body() if body is None else body,
    )


def test_construction_rejects_malformed_vmm_shareable_bodies():
    for bad in (b"", b"\x00" * 8, b"\x00" * 23, b"\x00" * 25, b"\x00" * 32):
        with pytest.raises(ValueError, match="exactly 24 bytes"):
            _vmm_shareable_descriptor(body=bad)

    reserved = bytearray(_vmm_shareable_body())
    reserved[4] = 1
    with pytest.raises(ValueError, match="reserved"):
        _vmm_shareable_descriptor(body=bytes(reserved))

    with pytest.raises(ValueError, match="shareable_handle"):
        _vmm_shareable_descriptor(body=_vmm_shareable_body(shareable_handle=0))

    with pytest.raises(ValueError, match="mapping_bytes"):
        _vmm_shareable_descriptor(body=_vmm_shareable_body(mapping_bytes=0))

    with pytest.raises(ValueError, match="mapping_bytes"):
        _vmm_shareable_descriptor(nbytes=64, body=_vmm_shareable_body(mapping_bytes=63))

    with pytest.raises(ValueError, match="device_id"):
        _vmm_shareable_descriptor(body=_vmm_shareable_body(device_id=-1))


def test_buffer_descriptor_wire_codec_round_trips_and_zeros_padding():
    desc = _vmm_shareable_descriptor(nbytes=96, body=_vmm_shareable_body(device_id=3, mapping_bytes=128))
    wire = _encode_buffer_descriptor_wire(desc)
    assert len(wire) == 88
    assert wire[5:8] == b"\x00" * 3
    assert wire[28:40] == b"\x00" * 12
    assert wire[54:56] == b"\x00" * 2
    assert wire[80:88] == b"\x00" * 8

    decoded = _decode_buffer_descriptor_wire(wire)
    assert decoded == desc
    assert decoded.identity == desc.identity
    assert decoded.backend_kind is BackendKind.VMM_SHAREABLE
    assert decoded.nbytes == 96
    assert decoded.body == _vmm_shareable_body(device_id=3, mapping_bytes=128)
    assert _encode_buffer_descriptor_wire(decoded) == wire


def test_buffer_descriptor_wire_codec_rejects_malformed_input():
    desc = _vmm_shareable_descriptor()
    wire = bytearray(_encode_buffer_descriptor_wire(desc))

    with pytest.raises(ValueError, match="exactly 88 bytes"):
        _decode_buffer_descriptor_wire(bytes(wire[:-1]))
    with pytest.raises(ValueError, match="exactly 88 bytes"):
        _decode_buffer_descriptor_wire(bytes(wire) + b"\x00")

    dirty_reserved = bytearray(wire)
    dirty_reserved[60] = 1  # body reserved at body[4]
    with pytest.raises(ValueError, match="reserved"):
        _decode_buffer_descriptor_wire(bytes(dirty_reserved))

    dirty_tail = bytearray(wire)
    dirty_tail[80] = 1  # unused body tail
    with pytest.raises(ValueError, match="reserved bytes"):
        _decode_buffer_descriptor_wire(bytes(dirty_tail))

    dirty_handle = bytearray(wire)
    dirty_handle[64:72] = (0).to_bytes(8, "little")
    with pytest.raises(ValueError, match="shareable_handle"):
        _decode_buffer_descriptor_wire(bytes(dirty_handle))

    dirty_pad = bytearray(wire)
    dirty_pad[5] = 0xA5
    dirty_pad[54] = 0xA5
    assert _decode_buffer_descriptor_wire(bytes(dirty_pad)) == desc


def test_wrap_vmm_shareable_uses_supplied_identity_and_is_not_public():
    identity = CanonicalIdentity(b"\x11" * OWNER_INSTANCE_ID_BYTES, 42, 3)
    wrapped = buffer_mod._wrap_vmm_shareable(
        device_ptr=0,
        nbytes=64,
        device_id=2,
        mapping_bytes=128,
        shareable_handle=0xABCD,
        identity=identity,
        owner_worker_path="L3/L2[1]",
        owner_worker_id=7,
    )
    assert wrapped.identity == identity
    assert wrapped.identity.buffer_id == 42
    assert wrapped.identity.generation == 3
    assert wrapped.address_space is AddressSpace.DEVICE
    assert wrapped.access is AccessMode.READWRITE
    assert wrapped.backend_kind is BackendKind.VMM_SHAREABLE
    assert wrapped.nbytes == 64
    assert wrapped.body == _vmm_shareable_body(device_id=2, shareable_handle=0xABCD, mapping_bytes=128)
    assert wrapped.base == 0
    assert wrapped.shm is None
    assert wrapped.owner_worker_id == 7

    desc = wrapped.to_descriptor()
    assert desc.identity == identity
    assert desc.nbytes == 64
    assert desc.body == wrapped.body

    wrapped.close()
    assert wrapped.closed
    with pytest.raises(ValueError, match="released"):
        wrapped.to_descriptor()
    wrapped.close()
    assert wrapped.closed

    assert "_wrap_vmm_shareable" not in buffer_mod.__all__
    assert not hasattr(BufferDescriptor, "pack")
    assert not hasattr(BufferDescriptor, "unpack")


def test_vmm_shareable_stays_closed_dispatch_in_importer_paths():
    identity = _identity()
    wrapped = buffer_mod._wrap_vmm_shareable(
        device_ptr=0x1000,
        nbytes=64,
        device_id=0,
        mapping_bytes=64,
        shareable_handle=1,
        identity=identity,
    )
    desc = wrapped.to_descriptor()
    query = BufferAccessQuery(BackendKind.VMM_SHAREABLE, DEVICE_AICPU, True, True)
    candidates = buffer_adapter_candidates(query)
    assert candidates
    assert all(c.profile is not AdapterProfile.DEVICE_LOCAL for c in candidates)
    assert all(c.profile is not AdapterProfile.HOST_VMM_COPY for c in candidates)

    chip = ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=bytes(identity.owner_instance_id))
    with pytest.raises(ValueError, match="direct map probe is not implemented"):
        select_adapter(desc, chip)
    reg = ImportRegistry(chip)
    with pytest.raises(ValueError, match="direct map probe is not implemented"):
        reg.materialize(desc)


def test_allocator_types_stay_out_of_the_public_surface():
    assert "EndpointBufferIdentityAllocator" not in buffer_mod.__all__
    assert "LocalEndpointBufferIdentityAllocator" not in buffer_mod.__all__
    assert "BufferIdentityExhaustedError" not in buffer_mod.__all__


def test_one_allocator_issues_consecutive_ids_to_interleaved_callers():
    nonce = mint_owner_instance_id()
    allocator = buffer_mod.LocalEndpointBufferIdentityAllocator(nonce)
    other = buffer_mod.LocalEndpointBufferIdentityAllocator(mint_owner_instance_id())
    seen = [int(allocator.burn_identity().buffer_id) for _ in range(2)]
    seen.append(int(other.burn_identity().buffer_id))
    seen.extend(int(allocator.burn_identity().buffer_id) for _ in range(2))
    assert seen[:2] == [1, 2]
    assert seen[2] == 1
    assert seen[3:] == [3, 4]
    assert int(other.burn_identity().buffer_id) == 2
    assert all(int(allocator.burn_identity().generation) == 1 for _ in range(1))


def test_concurrent_burns_from_one_allocator_do_not_repeat_ids():
    allocator = buffer_mod.LocalEndpointBufferIdentityAllocator(mint_owner_instance_id())
    barrier = threading.Barrier(8)
    found: list[int] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def burn() -> None:
        try:
            barrier.wait()
            local = [int(allocator.burn_identity().buffer_id) for _ in range(200)]
            with lock:
                found.extend(local)
        except BaseException as exc:  # noqa: BLE001 -- the test asserts the collected failure
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=burn) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert sorted(found) == list(range(1, 8 * 200 + 1))


def test_allocator_accepts_uint64_max_once_then_stays_exhausted():
    allocator = buffer_mod.LocalEndpointBufferIdentityAllocator(mint_owner_instance_id())
    allocator._next_buffer_id = (1 << 64) - 1
    identity = allocator.burn_identity()
    assert int(identity.buffer_id) == (1 << 64) - 1
    assert int(identity.generation) == 1
    for _ in range(3):
        with pytest.raises(buffer_mod.BufferIdentityExhaustedError, match="exhausted"):
            allocator.burn_identity()


def test_burn_stays_consumed_when_the_caller_fails():
    allocator = buffer_mod.LocalEndpointBufferIdentityAllocator(mint_owner_instance_id())

    def caller() -> None:
        identity = allocator.burn_identity()
        assert int(identity.buffer_id) == 1
        raise RuntimeError("caller failed after burn")

    with pytest.raises(RuntimeError, match="caller failed after burn"):
        caller()
    nxt = allocator.burn_identity()
    assert int(nxt.buffer_id) == 2


@pytest.mark.parametrize("transfer", [TensorTransfer.NONE, TensorTransfer.H2D])
def test_transfer_survives_mailbox_and_materialization_without_changing_identity(transfer):
    from _task_interface import materialize_task_args, read_args_from_blob  # noqa: PLC0415

    from tests.ut.py.test_worker._wire_blob import encode_blob  # noqa: PLC0415

    descriptor = _descriptor_with_path_id(0)
    tensor = descriptor.tensor((2,), DataType.FLOAT32)
    other = descriptor.tensor((2,), DataType.FLOAT32)
    assert tensor.buffer == other.buffer
    raw = ctypes.create_string_buffer(encode_blob([tensor, other], transfers=[transfer, TensorTransfer.H2D]))
    args = read_args_from_blob(ctypes.addressof(raw), len(raw))
    # Materialization resolves addresses; it must not read either tensor's contents.
    resolved = [
        (1, int(AddressSpace.HOST), int(transfer)),
        (1, int(AddressSpace.HOST), int(TensorTransfer.H2D)),
    ]
    native = materialize_task_args(args, resolved)
    assert args.transfer(0) == transfer
    assert native.transfer(0) == transfer
    assert native.transfer(1) == TensorTransfer.H2D
    assert native.tensor(0).data == native.tensor(1).data == 1
    assert native.tensor(0).address_space == AddressSpace.HOST


def test_chip_tensor_location_and_transfer_are_independent_of_legacy_flag():
    legacy = ChipTensor.make(1, (2,), DataType.FLOAT32)
    borrowed = ChipTensor.make(1, (2,), DataType.FLOAT32, child_memory=True)
    host = ChipTensor.make(1, (2,), DataType.FLOAT32, address_space=AddressSpace.HOST)
    args = ChipStorageTaskArgs()
    for tensor in (legacy, borrowed, host):
        args.add_tensor(tensor)
    args.add_tensor(host, transfer=TensorTransfer.NONE)
    assert [args.transfer(i) for i in range(4)] == [
        TensorTransfer.H2D,
        TensorTransfer.NONE,
        TensorTransfer.H2D,
        TensorTransfer.NONE,
    ]
    assert not hasattr(host, "transfer")
    host.shapes = (1, 2)
    host.child_memory = True
    args.add_tensor(host)
    assert args.transfer(4) == TensorTransfer.NONE
    assert args.tensor(3).address_space == AddressSpace.HOST
    with pytest.raises(ValueError, match="cannot be combined"):
        ChipTensor.make(1, (2,), DataType.FLOAT32, child_memory=False, address_space=AddressSpace.HOST)


@pytest.mark.parametrize(
    ("space", "transfer", "message"),
    [
        (AddressSpace.DEVICE, TensorTransfer.H2D, "H2D requires HOST"),
        (AddressSpace.DEVICE, TensorTransfer.MAP, "MAP requires HOST"),
        (AddressSpace.DEVICE, TensorTransfer.D2H, "D2H parameters are unsupported"),
        (AddressSpace.HOST, TensorTransfer.D2H, "D2H parameters are unsupported"),
    ],
)
def test_chip_tensor_rejects_unsupported_transfer(space, transfer, message):
    with pytest.raises(ValueError, match=message):
        ChipStorageTaskArgs().add_tensor(
            ChipTensor.make(1, (2,), DataType.FLOAT32, address_space=space), transfer=transfer
        )


def test_mailbox_rejects_unknown_transfer_instead_of_defaulting():
    from _task_interface import read_args_from_blob  # noqa: PLC0415

    from tests.ut.py.test_worker._wire_blob import encode_blob  # noqa: PLC0415

    descriptor = _descriptor_with_path_id(0)
    raw = bytearray(encode_blob([descriptor.tensor((2,), DataType.FLOAT32)]))
    raw[8 + 197] = 255  # Invocation transfer; offset independent of the decoder.
    blob = ctypes.create_string_buffer(bytes(raw))
    with pytest.raises(ValueError, match="unknown tensor transfer"):
        read_args_from_blob(ctypes.addressof(blob), len(blob))


def test_task_args_owns_transfer_without_mutating_the_source_view():
    tensor = _descriptor_with_path_id(0).tensor((2,), DataType.FLOAT32)
    args = TaskArgs()
    for transfer in (TensorTransfer.NONE, TensorTransfer.H2D, TensorTransfer.NONE):
        args.add_tensor(tensor, transfer=transfer)
    assert not hasattr(tensor, "transfer")
    assert [args.transfer(i) for i in range(3)] == [TensorTransfer.NONE, TensorTransfer.H2D, TensorTransfer.NONE]
    assert all(args.tensor(i).buffer == tensor.buffer for i in range(3))
    args.clear()
    args.add_tensor(tensor)
    assert args.transfer(0) == TensorTransfer.H2D


def test_map_and_native_aliases_materialize_per_argument():
    from _task_interface import materialize_task_args  # noqa: PLC0415

    descriptor = _descriptor_with_path_id(0)
    tensor = descriptor.tensor((1,), DataType.FLOAT32, byte_offset=4)
    args = TaskArgs()
    args.add_tensor(tensor, transfer=TensorTransfer.NONE)
    args.add_tensor(tensor, transfer=TensorTransfer.MAP)
    result = materialize_task_args(
        args,
        [
            (4096, int(AddressSpace.HOST), int(TensorTransfer.NONE)),
            (8192, int(AddressSpace.DEVICE), int(TensorTransfer.NONE)),
        ],
    )
    assert result.tensor(0).data == 4100
    assert result.tensor(1).data == 8196
    assert result.tensor(0).address_space == AddressSpace.HOST
    assert result.tensor(1).address_space == AddressSpace.DEVICE
    assert result.transfer(1) == TensorTransfer.NONE
    assert args.transfer(1) == TensorTransfer.MAP
    assert args.tensor(0) == args.tensor(1) == tensor


@pytest.mark.parametrize(
    "bindings, error",
    [
        ([], "binding count"),
        ([(4096, int(AddressSpace.HOST), int(TensorTransfer.MAP))], "invalid execution"),
        ([(4096, int(AddressSpace.DEVICE), int(TensorTransfer.H2D))], "prepared DEVICE/NONE"),
        ([(4096, 256, int(TensorTransfer.NONE))], "invalid execution"),
        ([(4096, int(AddressSpace.DEVICE), 256)], "invalid execution"),
        ([(0, int(AddressSpace.DEVICE), int(TensorTransfer.NONE))], "invalid address range"),
        ([((1 << 64) - 4, int(AddressSpace.DEVICE), int(TensorTransfer.NONE))], "invalid address range"),
    ],
)
def test_map_materialization_rejects_missing_or_unprepared_binding(bindings, error):
    from _task_interface import materialize_task_args  # noqa: PLC0415

    tensor = _descriptor_with_path_id(0).tensor((2,), DataType.FLOAT32)
    args = TaskArgs()
    args.add_tensor(tensor, transfer=TensorTransfer.MAP)
    with pytest.raises(ValueError, match=error):
        materialize_task_args(args, bindings)


def _slice_descriptor(backing, offset, nbytes, buffer_id, *, producer=None):
    assert backing.shm is not None
    return BufferDescriptor(
        identity=CanonicalIdentity(bytes(backing.identity.owner_instance_id), buffer_id, 1),
        owner_worker_path_id=backing.owner_worker_path_id,
        address_space=AddressSpace.HOST,
        access=AccessMode.READWRITE,
        backend_kind=BackendKind.SHARED_FD_SLICE,
        nbytes=nbytes,
        body=(os.getpid() if producer is None else producer).to_bytes(4, "little")
        + backing.shm._fd.to_bytes(4, "little")
        + offset.to_bytes(8, "little"),
    )


def test_foreign_heap_slice_requires_matching_inherited_fd_registration():
    backing = create_host_shared_buffer(64, mint_owner_instance_id(), 1)
    producer = os.getpid() + 1
    desc = _slice_descriptor(backing, 16, 16, 2, producer=producer)
    assert backing.shm is not None
    owner, fd = bytes(backing.identity.owner_instance_id), backing.shm._fd
    try:
        for facts in ((), ((owner, producer + 1, (fd,)),), ((mint_owner_instance_id(), producer, (fd,)),)):
            registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, shared_heap_files=facts))
            try:
                with pytest.raises(ValueError, match="fd was not attached"):
                    registry.materialize(desc)
            finally:
                registry.close()
        registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, shared_heap_files=((owner, producer, (fd,)),)))
        try:
            assert registry.materialize(desc).base != 0
        finally:
            registry.close()
    finally:
        backing.close()


def test_shm_slices_share_one_mapping_and_bound_sub_views():
    backing = create_host_shared_buffer(4096, mint_owner_instance_id(), 1)
    assert backing.shm is not None and backing.shm.buf is not None
    registry = ImportRegistry(
        ImportContext(
            deployment=HOST_CPU,
            shared_heap_files=((bytes(backing.identity.owner_instance_id), os.getpid(), (backing.shm._fd,)),),
        )
    )
    try:
        backing.shm.buf[:4096] = b"!" * 4096
        first = registry.materialize(_slice_descriptor(backing, 128, 16, 2))
        second = registry.materialize(_slice_descriptor(backing, 1024, 16, 3))
        assert first.shm is second.shm
        assert second.base - first.base == 896
        argument = MappedArg(second, 4, (3,), (1,), DataType.INT32.value, TensorArgType.OUTPUT_EXISTING)
        view = argument.buffer
        try:
            assert len(view) == 12
            view[:] = b"x" * 12
        finally:
            view.release()
        assert bytes(backing.shm.buf[1023:1041]) == b"!!!!!" + b"x" * 12 + b"!"
        registry.unregister(first.identity)
        assert ctypes.string_at(second.base, 16) == b"!!!!" + b"x" * 12
        registry.unregister(second.identity)
        assert not registry._shared_backings
    finally:
        registry.close()
        backing.close()


def test_mailbox_heap_keeps_one_file_and_no_slice_identities():
    backing = create_host_shared_buffer(4096, mint_owner_instance_id(), 1)
    assert backing.shm is not None
    owner = bytes(backing.identity.owner_instance_id)
    registry = ImportRegistry(
        ImportContext(deployment=HOST_CPU, shared_heap_files=((owner, os.getpid(), (backing.shm._fd,)),), mailbox=True),
    )
    try:
        first = registry.materialize(_slice_descriptor(backing, 64, 16, 2))
        for identity in range(3, 67):
            other = registry.materialize(_slice_descriptor(backing, 128, 16, identity))
            assert other.shm is first.shm
            assert other.base == first.base + 64
        assert not registry._by_identity
        assert not registry._mapping_uses
        assert len(registry._heap_files) == 1
        with first._host_view() as view:
            assert len(view) == 16
            with pytest.raises(BufferError):
                registry.close()
            assert len(registry._heap_files) == 1
        registry.close()
        assert not registry._heap_files
    finally:
        registry.close()
        backing.close()


def test_chip_mailbox_heap_h2d_uses_inherited_file_with_child_mappings():
    backing = create_host_shared_buffer(4096, mint_owner_instance_id(), 1)
    assert backing.shm is not None
    owner = bytes(backing.identity.owner_instance_id)
    registry = ImportRegistry(
        ImportContext(
            deployment=DEVICE_AICPU, shared_heap_files=((owner, os.getpid(), (backing.shm._fd,)),), mailbox=True
        ),
    )
    registry.host_mappings = ChildHostMappings(
        None, registry, owner_instance_id=owner, rank=0, rank_count=1, alive=lambda: True
    )
    try:
        desc = _slice_descriptor(backing, 64, 16, 2)
        args = TaskArgs()
        args.add_tensor(re_export(desc).tensor((4,), DataType.INT32), transfer=TensorTransfer.H2D)
        image = registry._materialize_chip_args(args)
        assert image.tensor(0).data == registry.materialize(desc).base
        assert image.transfer(0) == TensorTransfer.H2D
        assert not registry._by_identity
    finally:
        registry.close()
        backing.close()


@pytest.mark.parametrize("leaf", ["sub", "chip"])
def test_mailbox_rejects_conflicting_slices_in_one_invocation(leaf):
    from tests.ut.py.test_worker._wire_blob import encode_blob  # noqa: PLC0415

    backing = create_host_shared_buffer(4096, mint_owner_instance_id(), 1)
    assert backing.shm is not None
    owner = bytes(backing.identity.owner_instance_id)
    registry = ImportRegistry(
        ImportContext(
            deployment=HOST_CPU if leaf == "sub" else DEVICE_AICPU,
            shared_heap_files=((owner, os.getpid(), (backing.shm._fd,)),),
            mailbox=True,
        ),
    )
    try:
        views = [
            re_export(_slice_descriptor(backing, offset, 16, 2)).tensor((4,), DataType.INT32) for offset in (64, 128)
        ]
        if leaf == "sub":
            blob = ctypes.create_string_buffer(encode_blob(views))
            with pytest.raises(ValueError, match="different descriptor"):
                registry.mapped_args_from_blob(ctypes.addressof(blob), len(blob))
        else:
            args = TaskArgs()
            for view in views:
                args.add_tensor(view, transfer=TensorTransfer.H2D)
            with pytest.raises(ValueError, match="different descriptor"):
                registry._materialize_chip_args(args)
        assert not registry._loans
        assert not registry._by_identity
        # An aborted batch must not constrain a later task using the same file.
        registry.materialize(views[1].buffer)
        assert not registry._loans
    finally:
        registry.close()
        backing.close()


def test_shm_slice_checks_actual_backing_span():
    backing = create_host_shared_buffer(64, mint_owner_instance_id(), 1)
    assert backing.shm is not None and backing.shm.buf is not None
    registry = ImportRegistry(
        ImportContext(
            deployment=HOST_CPU,
            shared_heap_files=((bytes(backing.identity.owner_instance_id), os.getpid(), (backing.shm._fd,)),),
        )
    )
    try:
        size = backing.shm.size
        for offset, nbytes in [(size + 1, 0), (size - 1, 2)]:
            with pytest.raises(ValueError, match="descriptor span"):
                registry.materialize(_slice_descriptor(backing, offset, nbytes, 2))
        assert not registry._shared_backings
    finally:
        registry.close()
        backing.close()


@pytest.mark.parametrize(
    "backend,access",
    [
        (BackendKind.FORK_COW, AccessMode.READ),
        (BackendKind.FORK_SHM, AccessMode.READWRITE),
    ],
)
def test_new_interpreter_context_refuses_unimported_fork_address(backend, access):
    storage = ctypes.create_string_buffer(16)
    backing = wrap_fork_inherited(
        ctypes.addressof(storage),
        16,
        mint_owner_instance_id(),
        1,
        backend_kind=backend,
        access=access,
    )
    registry = ImportRegistry(ImportContext(deployment=HOST_CPU, fork_inherited=False))
    with pytest.raises(ValueError, match="fork-inherited VA"):
        registry.materialize(backing.to_descriptor())


def test_shared_fd_close_failure_retains_mapping_for_retry():
    backing = create_host_shared_buffer(64, mint_owner_instance_id(), 1)
    assert backing.shm is not None and backing.shm.buf is not None
    registry = ImportRegistry(
        ImportContext(
            deployment=HOST_CPU,
            shared_heap_files=((bytes(backing.identity.owner_instance_id), os.getpid(), (backing.shm._fd,)),),
        )
    )
    try:
        imported = registry.materialize(_slice_descriptor(backing, 16, 16, 2))
        view = MappedArg(imported, 0, (4,), (1,), DataType.INT32.value, TensorArgType.INPUT).buffer
        with pytest.raises(BufferError):
            registry.close()
        assert imported.identity in registry._by_identity
        assert len(registry._shared_backings) == 1
        view.release()
        registry.close()
        assert not registry._by_identity
        assert not registry._shared_backings
    finally:
        registry.close()
        backing.close()


def test_buffer_tensor_validation_and_dtype_wire_values():
    backing = wrap_device_malloc(0x1000, 64, mint_owner_instance_id(), 1, "L2")
    t_enum = backing.tensor((4,), DataType.FLOAT32)
    t_int = backing.tensor((4,), int(DataType.FLOAT32.value))
    assert t_enum == t_int
    assert t_enum == Tensor(backing, shapes=(4,), dtype=DataType.FLOAT32)
    assert backing.tensor((4,), DataType.FLOAT32, strides=None) == Tensor(
        backing, shapes=(4,), dtype=DataType.FLOAT32, strides=None
    )

    for bad_dtype in (-1, 256):
        with pytest.raises(RuntimeError):
            backing.tensor((4,), bad_dtype)
        with pytest.raises(RuntimeError):
            Tensor(backing, shapes=(4,), dtype=bad_dtype)

    # bool and int subclasses must keep exact parity with Tensor(backing, ...).
    class _IntSub(int):
        pass

    assert backing.tensor((4,), False) == Tensor(backing, shapes=(4,), dtype=False)
    assert backing.tensor((4,), DataType.UINT8, byte_offset=_IntSub(0)) == Tensor(
        backing, shapes=(4,), dtype=DataType.UINT8, byte_offset=_IntSub(0)
    )
    assert backing.tensor((4,), DataType.UINT8, byte_offset=True) == Tensor(
        backing, shapes=(4,), dtype=DataType.UINT8, byte_offset=True
    )

    class _RejectingSource:
        def validate(self, identity, descriptor):
            raise ValueError(f"tampered descriptor for {identity}")

        def close(self, identity):
            pass

    def _assert_same_error(buf, shapes, dtype, *, strides: object = None, byte_offset: object = 0):
        expected_exc = None
        try:
            Tensor(buf, shapes=shapes, dtype=dtype, strides=strides, byte_offset=byte_offset)
        except Exception as exc:  # noqa: BLE001
            expected_exc = type(exc)
        assert expected_exc is not None, f"expected Tensor() to fail for {(shapes, dtype, strides, byte_offset)!r}"
        with pytest.raises(expected_exc):
            buf.tensor(shapes, dtype, strides=strides, byte_offset=byte_offset)

    # Compare Buffer.tensor() against Tensor(Buffer, ...) across rejecting-source, closed,
    # frozen-open, and frozen-closed states for None shapes/dtype, valid strides=None,
    # malformed non-None arguments, and invalid byte_offset values.
    backing._source_registration = (_RejectingSource(), backing.identity)  # noqa: SLF001
    for args_case in (
        ((4,), DataType.FLOAT32, None, 0),
        (None, DataType.UINT8, None, 0),
        ((1,), None, None, 0),
        ("invalid", DataType.UINT8, None, 0),
        ((1,), "invalid", None, 0),
        ((1,), DataType.UINT8, "invalid", 0),
        ((1,), DataType.UINT8, None, "invalid"),
        ((1,), DataType.UINT8, None, -1),
        ((1,), DataType.UINT8, None, 1 << 64),
    ):
        _assert_same_error(backing, args_case[0], args_case[1], strides=args_case[2], byte_offset=args_case[3])

    backing._source_registration = None  # noqa: SLF001
    backing.close()
    for args_case in (
        ((4,), DataType.FLOAT32, None, 0),
        (None, DataType.UINT8, None, 0),
        ((1,), None, None, 0),
        ("invalid", DataType.UINT8, None, 0),
        ((1,), "invalid", None, 0),
        ((1,), DataType.UINT8, "invalid", 0),
        ((1,), DataType.UINT8, None, "invalid"),
        ((1,), DataType.UINT8, None, -1),
        ((1,), DataType.UINT8, None, 1 << 64),
    ):
        _assert_same_error(backing, args_case[0], args_case[1], strides=args_case[2], byte_offset=args_case[3])

    frozen = wrap_device_malloc(0x2000, 64, mint_owner_instance_id(), 2, "L2")
    frozen.freeze_descriptor()
    assert frozen.tensor((4,), DataType.FLOAT32) == Tensor(frozen, shapes=(4,), dtype=DataType.FLOAT32)
    for args_case in (
        (None, DataType.UINT8, None, 0),
        ((1,), None, None, 0),
        ((1,), DataType.UINT8, None, "invalid"),
        ((1,), DataType.UINT8, None, -1),
        ((1,), DataType.UINT8, None, 1 << 64),
    ):
        _assert_same_error(frozen, args_case[0], args_case[1], strides=args_case[2], byte_offset=args_case[3])
    frozen.close()
    for args_case in (
        ((4,), DataType.FLOAT32, None, 0),
        (None, DataType.UINT8, None, 0),
        ((1,), None, None, 0),
        ((1,), DataType.UINT8, None, "invalid"),
    ):
        _assert_same_error(frozen, args_case[0], args_case[1], strides=args_case[2], byte_offset=args_case[3])

    # Subclasses and unbound calls must preserve Tensor(self, ...) parity instead of trusting
    # custom to_descriptor() return values or assuming self is an exact Buffer.
    class _ValidBufferSub(Buffer):
        pass

    class _NoneDescBufferSub(Buffer):
        def to_descriptor(self):
            return None  # type: ignore[return-value]

    class _FakeDesc:
        def tensor(self, shapes, dtype, strides=None, byte_offset=0):
            return ("forged", shapes, dtype, strides, byte_offset)

    class _ForgingBufferSub(Buffer):
        def to_descriptor(self):
            return _FakeDesc()  # type: ignore[return-value]

    def _make_sub(cls, addr: int, buf_id: int):
        tmpl = wrap_device_malloc(addr, 64, mint_owner_instance_id(), buf_id, "L2")
        return cls(
            identity=tmpl.identity,
            address_space=tmpl.address_space,
            access=tmpl.access,
            backend_kind=tmpl.backend_kind,
            nbytes=tmpl.nbytes,
            body=tmpl.body,
            base=tmpl.base,
        )

    valid_sub = _make_sub(_ValidBufferSub, 0x3000, 3)
    assert valid_sub.tensor((4,), DataType.FLOAT32) == Tensor(valid_sub, shapes=(4,), dtype=DataType.FLOAT32)

    none_sub = _make_sub(_NoneDescBufferSub, 0x4000, 4)
    _assert_same_error(none_sub, (4,), DataType.FLOAT32)

    forging_sub = _make_sub(_ForgingBufferSub, 0x5000, 5)
    _assert_same_error(forging_sub, (4,), DataType.FLOAT32)

    with pytest.raises(TypeError):
        Buffer.tensor(123, (4,), DataType.FLOAT32)  # type: ignore[arg-type]
    valid_desc = valid_sub.to_descriptor()
    assert Buffer.tensor(valid_desc, (4,), DataType.FLOAT32) == Tensor(  # type: ignore[arg-type]
        valid_desc, shapes=(4,), dtype=DataType.FLOAT32
    )
