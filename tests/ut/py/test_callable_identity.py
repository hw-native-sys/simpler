# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import contextlib
import ctypes
import hashlib
import itertools
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.shared_memory import SharedMemory
from typing import cast
from unittest.mock import MagicMock

import pytest
import simpler.worker as worker_mod
from simpler import callable_identity
from simpler.buffer import ImportContext, ImportRegistry, mint_owner_instance_id, wrap_fork_inherited
from simpler.callable_identity import (
    CallableHandle,
    CallableKindName,
    TargetNamespaceName,
    build_chip_callable_descriptor,
    build_python_import_descriptor,
    build_python_serialized_descriptor,
    compute_callable_hashid,
    hashid_to_digest,
    parse_python_import_target,
    validate_hashid,
)
from simpler.comm_endpoints import HOST_CPU
from simpler.orchestrator import Orchestrator
from simpler.remote_l3_limits import MAX_FRAME_BYTES
from simpler.remote_l3_protocol import (
    CallableKind,
    ChipCallableBlobLocation,
    RemoteChipCallablePayload,
    RemoteRegistryTarget,
    encode_register_callable_command,
    encode_remote_chip_callable_payload,
)
from simpler.remote_l3_session import (
    _install_manifest_dispatcher_registry,
    _install_manifest_inner_registry,
    _prepare_register_callable,
    _unpublish_inner_handle,
    get_inner_handle,
)
from simpler.task_interface import (
    ChipCallable,
    DataType,
    RemoteAddressSpace,
    RemoteBufferExport,
    RemoteBufferHandle,
    RemoteTensorRef,
    TaskArgs,
    TensorArgType,
    get_element_size,
)
from simpler.worker import (
    _CTRL_OFF_ARG0,
    _CTRL_SHM_NAME_BYTES,
    _OFF_ARGS,
    RemoteCallable,
    Worker,
    _ctrl_payload,
    _pack_py_callable_payload,
)

_LOCAL_REF_BID = itertools.count(1)


def _local_ref(addr, shapes, dtype):
    """A local host (non-remote, non-child-memory) ``Tensor`` at ``addr`` — a bare arg carrying no
    sidecar. FORK_SHM (host) so it is not treated as a child device pointer by the dispatch guard."""
    nbytes = get_element_size(dtype)
    for s in shapes:
        nbytes *= int(s)
    return wrap_fork_inherited(addr, nbytes, mint_owner_instance_id(), next(_LOCAL_REF_BID), "L3").tensor(
        tuple(shapes), int(dtype.value)
    )


def _py_target(args):
    return args


def _remote_noop_orch(orch, args, cfg):
    return None


# A remote runner's orchestration function receives address-free wire ``Tensor`` args, so one that
# computes in-process reaches the bytes the way every other consumer does: map the embedded
# descriptor once, keyed by canonical identity, and index the view from the mapped base.
_REMOTE_ORCH_IMPORTS = ImportRegistry(ImportContext(deployment=HOST_CPU))


def _remote_u8_view(tensor):
    nbytes = int(get_element_size(DataType(tensor.dtype)))
    for extent in tensor.shapes:
        nbytes *= int(extent)
    base = _REMOTE_ORCH_IMPORTS.materialize(tensor.buffer).base
    return (ctypes.c_ubyte * nbytes).from_address(base + int(tensor.byte_offset))


def _remote_increment_u8_orch(orch, args, cfg):
    data = _remote_u8_view(args.tensor(0))
    for i in range(len(data)):
        data[i] = (int(data[i]) + 1) & 0xFF


class _FakeRemoteControlResult:
    def __init__(self, worker_id: int, ok: bool = True, error_message: str = ""):
        self.worker_type = "NEXT_LEVEL"
        self.worker_id = worker_id
        self.ok = ok
        self.error_message = error_message


def _remote_inner_sub_noop(args):
    if args.scalar_count() != 1 or args.scalar(0) != 17:
        raise RuntimeError("inner sub args mismatch")


_INNER_SUB_HASHID = compute_callable_hashid(
    build_python_import_descriptor("tests.ut.py.test_callable_identity", "_remote_inner_sub_noop")
)
_REMOTE_NOOP_ORCH_TARGET = "tests.ut.py.test_callable_identity:_remote_noop_orch"
_REMOTE_NOOP_ORCH_HASHID = compute_callable_hashid(
    build_python_import_descriptor("tests.ut.py.test_callable_identity", "_remote_noop_orch")
)


def _remote_chip_register_payload(chip: ChipCallable, *, platform: str, runtime: str) -> tuple[bytes, bytes]:
    blob = ctypes.string_at(int(chip.buffer_ptr()), int(chip.buffer_size()))
    descriptor = build_chip_callable_descriptor(
        target=chip,
        platform=platform,
        runtime=runtime,
    )
    digest = hashid_to_digest(compute_callable_hashid(descriptor))
    payload = encode_remote_chip_callable_payload(
        RemoteChipCallablePayload(
            descriptor_bytes=descriptor,
            blob_location=ChipCallableBlobLocation.INLINE_BLOB,
            blob_size=len(blob),
            blob_sha256=hashlib.sha256(blob).digest(),
            inline_blob=blob,
            staged_blob_token=b"",
        )
    )
    return digest, payload


def _configure_direct_workers(worker, count=1):
    topology = worker_mod.build_l4_mpi_topology(
        {"children": [{"num_sub_workers": 1} for _ in range(count)]}, platform="a2a3sim"
    )
    return worker._configure_mpi_direct(
        worker_mod.MpiDirectTopology.from_dict(topology), 1, worker_mod._MpiDirectTransportHub(MAX_FRAME_BYTES)
    )


def test_python_descriptor_hash_is_stable_for_same_serialized_payload():
    payload = _pack_py_callable_payload(_py_target)
    descriptor = build_python_serialized_descriptor(payload)

    hashid = compute_callable_hashid(descriptor)

    assert hashid == compute_callable_hashid(build_python_serialized_descriptor(payload))
    assert len(hashid_to_digest(hashid)) == 32


def test_chip_descriptor_changes_when_callable_blob_changes():
    first = ChipCallable.build(signature=[], func_name="x", binary=b"\x01", children=[])
    second = ChipCallable.build(signature=[], func_name="y", binary=b"\x02", children=[])

    assert compute_callable_hashid(build_chip_callable_descriptor(target=first)) != compute_callable_hashid(
        build_chip_callable_descriptor(target=second)
    )


def test_remote_inner_chip_callable_payload_validates_descriptor_and_context():
    chip = ChipCallable.build(signature=[], func_name="x", binary=b"\x01", children=[])
    digest, payload = _remote_chip_register_payload(
        chip,
        platform="a2a3sim",
        runtime="tensormap_and_ringbuffer",
    )
    command = encode_register_callable_command(
        RemoteRegistryTarget.INNER_L3_WORKER,
        CallableKind.CHIP_CALLABLE,
        digest,
        1,
        payload,
    )

    got_digest, got_kind, got_registry, got_target = _prepare_register_callable(
        command,
        {"platform": "a2a3sim", "runtime": "tensormap_and_ringbuffer"},
    )

    assert got_digest == digest
    assert got_kind == CallableKind.CHIP_CALLABLE
    assert got_registry == RemoteRegistryTarget.INNER_L3_WORKER
    assert isinstance(got_target, ChipCallable)


def test_remote_dispatcher_rejects_chip_callable_target():
    command = encode_register_callable_command(
        RemoteRegistryTarget.REMOTE_TASK_DISPATCHER,
        CallableKind.CHIP_CALLABLE,
        b"\x00" * 32,
        1,
        b"",
    )

    with pytest.raises(ValueError, match="REMOTE_TASK_DISPATCHER only accepts PYTHON_IMPORT"):
        _prepare_register_callable(command, {"platform": "a2a3sim", "runtime": "tensormap_and_ringbuffer"})


def test_remote_register_rejects_python_serialized_without_negotiation():
    command = encode_register_callable_command(
        RemoteRegistryTarget.REMOTE_TASK_DISPATCHER,
        CallableKind.PYTHON_SERIALIZED,
        b"\x00" * 32,
        1,
        b"serialized",
    )

    with pytest.raises(ValueError, match="PYTHON_SERIALIZED is not negotiated"):
        _prepare_register_callable(command, {"platform": "a2a3sim", "runtime": "tensormap_and_ringbuffer"})


def test_remote_dispatcher_dynamic_register_hashid_matches_manifest_path():
    digest = hashid_to_digest(_REMOTE_NOOP_ORCH_HASHID)
    command = encode_register_callable_command(
        RemoteRegistryTarget.REMOTE_TASK_DISPATCHER,
        CallableKind.PYTHON_IMPORT,
        digest,
        1,
        _REMOTE_NOOP_ORCH_TARGET.encode("utf-8"),
    )

    got_digest, got_kind, got_registry, got_target = _prepare_register_callable(
        command,
        {"platform": "a2a3sim", "runtime": "tensormap_and_ringbuffer"},
    )
    installed = _install_manifest_dispatcher_registry(
        {
            "platform": "a2a3sim",
            "runtime": "tensormap_and_ringbuffer",
            "remote_task_dispatcher": [
                {
                    "hashid": _REMOTE_NOOP_ORCH_HASHID,
                    "kind": "PYTHON_IMPORT",
                    "target_registry": "REMOTE_TASK_DISPATCHER",
                    "target": _REMOTE_NOOP_ORCH_TARGET,
                }
            ],
        }
    )

    assert got_digest == digest
    assert got_kind == CallableKind.PYTHON_IMPORT
    assert got_registry == RemoteRegistryTarget.REMOTE_TASK_DISPATCHER
    assert installed == {got_digest: got_target}


def test_remote_inner_chip_callable_rejects_staged_blob_without_negotiation():
    payload = encode_remote_chip_callable_payload(
        RemoteChipCallablePayload(
            descriptor_bytes=b"descriptor",
            blob_location=ChipCallableBlobLocation.STAGED_BLOB,
            blob_size=4,
            blob_sha256=hashlib.sha256(b"abcd").digest(),
            inline_blob=b"",
            staged_blob_token=b"token",
        )
    )
    command = encode_register_callable_command(
        RemoteRegistryTarget.INNER_L3_WORKER,
        CallableKind.CHIP_CALLABLE,
        b"\x00" * 32,
        1,
        payload,
    )

    with pytest.raises(ValueError, match="STAGED_BLOB is unsupported"):
        _prepare_register_callable(command, {"platform": "a2a3sim", "runtime": "tensormap_and_ringbuffer"})


def test_remote_manifest_inner_python_import_installs_session_handle():
    worker = Worker(
        level=3, platform="a2a3sim", runtime="tensormap_and_ringbuffer", num_sub_workers=1, l2_transport="mailbox"
    )
    digest = hashid_to_digest(_INNER_SUB_HASHID)
    handles = {}
    try:
        worker.init()
        handles = _install_manifest_inner_registry(
            {
                "platform": "a2a3sim",
                "runtime": "tensormap_and_ringbuffer",
                "inner_l3_worker": [
                    {
                        "hashid": digest.hex(),
                        "kind": "PYTHON_IMPORT",
                        "target_registry": "INNER_L3_WORKER",
                        "target": "tests.ut.py.test_callable_identity:_remote_inner_sub_noop",
                    }
                ],
            },
            worker,
        )

        handle = get_inner_handle(_INNER_SUB_HASHID)

        assert handles[(CallableKind.PYTHON_IMPORT, digest)] is handle
        assert handle.kind == "PYTHON_IMPORT"
        assert handle.target_namespace == "LOCAL_PYTHON"
    finally:
        for handle in handles.values():
            try:
                worker.unregister(handle)
            except Exception:
                pass
        _unpublish_inner_handle(digest)
        worker.close()


def test_remote_manifest_inner_chip_callable_installs_session_handle():
    chip = ChipCallable.build(signature=[], func_name="x", binary=b"\x01", children=[])
    digest, payload = _remote_chip_register_payload(
        chip,
        platform="a2a3sim",
        runtime="tensormap_and_ringbuffer",
    )
    worker = Worker(level=3, platform="a2a3sim", runtime="tensormap_and_ringbuffer", num_sub_workers=0)
    handles = {}
    try:
        worker.init()
        handles = _install_manifest_inner_registry(
            {
                "platform": "a2a3sim",
                "runtime": "tensormap_and_ringbuffer",
                "inner_l3_worker": [
                    {
                        "hashid": digest.hex(),
                        "kind": "CHIP_CALLABLE",
                        "target_registry": "INNER_L3_WORKER",
                        "payload_version": 1,
                        "payload_hex": payload.hex(),
                    }
                ],
            },
            worker,
        )

        handle = get_inner_handle(digest.hex())

        assert handles[(CallableKind.CHIP_CALLABLE, digest)] is handle
        assert handle.kind == "CHIP_CALLABLE"
        assert handle.target_namespace == "LOCAL_CHIP"
    finally:
        for handle in handles.values():
            try:
                worker.unregister(handle)
            except Exception:
                pass
        _unpublish_inner_handle(digest)
        worker.close()


def test_python_import_descriptor_hash_is_stable():
    module, qualname = parse_python_import_target("pkg.mod:Class.method")
    descriptor = build_python_import_descriptor(module, qualname)

    assert compute_callable_hashid(descriptor) == compute_callable_hashid(
        build_python_import_descriptor("pkg.mod", "Class.method")
    )


def test_raw_control_payload_uses_explicit_size():
    payload = b"tests.ut.py.test_callable_identity:_remote_inner_sub_noop"
    shm = SharedMemory(create=True, size=len(payload) + 16)
    try:
        assert shm.buf is not None
        shm.buf[: len(payload)] = payload
        frame = bytearray(_OFF_ARGS + _CTRL_SHM_NAME_BYTES)
        struct.pack_into("Q", frame, _CTRL_OFF_ARG0, len(payload))
        frame[_OFF_ARGS : _OFF_ARGS + len(shm.name)] = shm.name.encode()
        with _ctrl_payload(memoryview(frame), what="Python callable") as staged:
            assert bytes(staged) == payload
        with pytest.raises(ValueError, match="released memoryview"):
            bytes(staged)

        struct.pack_into("Q", frame, _CTRL_OFF_ARG0, shm.size + 1)
        with (
            pytest.raises(RuntimeError, match="exceeds staged shm"),
            _ctrl_payload(memoryview(frame), what="Python callable"),
        ):
            pytest.fail("oversized payload was accepted")
    finally:
        shm.close()
        shm.unlink()


@pytest.mark.parametrize("target", ["pkg.mod.fn", ":fn", "pkg:", ".pkg:fn", "pkg.mod:<locals>.fn", "pkg.mod:bad-name"])
def test_python_import_target_validation_rejects_invalid_targets(target):
    with pytest.raises((TypeError, ValueError)):
        RemoteCallable(target)


@pytest.mark.parametrize("hashid", ["", "sha256:ABC", "md5:" + "0" * 64, "sha256:" + "0" * 63])
def test_hashid_validation_rejects_noncanonical_values(hashid):
    with pytest.raises(ValueError, match="HASHID_FORMAT_INVALID"):
        validate_hashid(hashid)


def test_callable_identity_public_exports_do_not_include_worker_state():
    assert "CallableHandle" in callable_identity.__all__
    assert "_CallableIdentityState" not in callable_identity.__all__


def test_worker_register_returns_opaque_handle_and_deduplicates_same_identity():
    worker = Worker(level=3, num_sub_workers=0)
    try:
        first = worker.register(_py_target)
        second = worker.register(_py_target)

        assert isinstance(first, CallableHandle)
        assert not isinstance(first, int)
        assert first.hashid == second.hashid
        assert first.digest == second.digest
        assert first._handle_id != second._handle_id
        assert worker._identity_registry[first.digest].slot_id >= 0
        assert len(worker._callable_registry) == 1
        assert worker._identity_registry[first.digest].ref_count == 2
    finally:
        worker.close()


def test_remote_callable_register_requires_explicit_remote_workers():
    worker = Worker(level=4, num_sub_workers=0)
    try:
        with pytest.raises(RuntimeError, match="Direct MPI deployment is required"):
            worker.register(RemoteCallable("pkg.remote:orch"), workers=[0])

        (worker_id,) = _configure_direct_workers(worker)
        with pytest.raises(ValueError, match="workers must be an explicit non-empty list"):
            worker.register(RemoteCallable("pkg.remote:orch"))

        handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=[worker_id])
        state = worker._resolve_handle(handle)
        assert handle.kind == "PYTHON_IMPORT"
        assert handle.target_namespace == "REMOTE_TASK_DISPATCHER"
        assert state.eligible_worker_ids == (worker_id,)
        assert state.slot_id == -1
        assert worker._callable_registry == {}
    finally:
        worker.close()


def test_chip_submit_uses_chip_index_worker_id():
    class FakeCOrchestrator:
        def submit_next_level(self, *args):
            self.submit_next_level_args = args

    handle = CallableHandle(
        "sha256:" + "00" * 32,
        "CHIP_CALLABLE",
        "LOCAL_CHIP",
    )
    fake = FakeCOrchestrator()
    orch = Orchestrator(fake)

    orch.submit_next_level(handle, TaskArgs(), worker=0)

    call = fake.submit_next_level_args
    assert call[5] == 0
    assert call[6] == []


def test_next_level_submit_returns_native_task_handle():
    task_handle = object()

    class FakeCOrchestrator:
        def submit_next_level(self, *args):
            self.submit_next_level_args = args
            return task_handle

    handle = CallableHandle(
        "sha256:" + "00" * 32,
        "CHIP_CALLABLE",
        "LOCAL_CHIP",
    )
    orch = Orchestrator(FakeCOrchestrator())

    result = orch.submit_next_level(handle, TaskArgs(), worker=0)

    assert result is task_handle


def test_next_level_submit_requires_valid_explicit_targets():
    class FakeCOrchestrator:
        def submit_next_level(self, *args):
            self.submit_next_level_args = args

        def submit_next_level_group(self, *args):
            self.submit_next_level_group_args = args

    handle = CallableHandle("sha256:" + "00" * 32, "CHIP_CALLABLE", "LOCAL_CHIP")
    orch = Orchestrator(FakeCOrchestrator())

    with pytest.raises(TypeError, match="worker"):
        orch.submit_next_level(handle, TaskArgs())
    with pytest.raises(ValueError, match="non-negative"):
        orch.submit_next_level(handle, TaskArgs(), worker=-1)
    for worker in (True, 1.0, "1"):
        with pytest.raises(TypeError, match="integer"):
            orch.submit_next_level(handle, TaskArgs(), worker=cast(int, worker))
    with pytest.raises(TypeError, match="workers"):
        orch.submit_next_level_group(handle, [TaskArgs()])
    with pytest.raises(ValueError, match="length"):
        orch.submit_next_level_group(handle, [TaskArgs(), TaskArgs()], workers=[0])
    with pytest.raises(ValueError, match="non-negative"):
        orch.submit_next_level_group(handle, [TaskArgs()], workers=[-1])
    for worker in (True, 1.0, "1"):
        with pytest.raises(TypeError, match="integer"):
            orch.submit_next_level_group(handle, [TaskArgs()], workers=[worker])
    with pytest.raises(ValueError, match="duplicate"):
        orch.submit_next_level_group(handle, [TaskArgs(), TaskArgs()], workers=[0, 0])


def _remote_allocation(worker, worker_id=0, *, buffer_id=1, nbytes=4):
    handle = RemoteBufferHandle._from_remote_allocation(
        worker_id=worker_id,
        buffer_id=buffer_id,
        generation=1,
        address_space=RemoteAddressSpace.REMOTE_DEVICE,
        nbytes=nbytes,
    )
    return worker._bind_remote_buffer(handle)


def test_remote_callable_submit_passes_remote_sidecar_to_cpp_facade():
    class FakeCOrchestrator:
        def submit_next_level(self, *args):
            self.submit_next_level_args = args

        def submit_next_level_group(self, *args):
            self.submit_next_level_group_args = args

    worker = Worker(level=4, num_sub_workers=0)
    try:
        (worker_id,) = _configure_direct_workers(worker)
        handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=[worker_id])
        fake = FakeCOrchestrator()
        orch = Orchestrator(fake, worker=worker)  # type: ignore[arg-type]

        buf = _remote_allocation(worker, worker_id, nbytes=16)
        args = TaskArgs()
        args.add_tensor(RemoteTensorRef(buf, shape=(4,), dtype=DataType.UINT8), TensorArgType.INPUT)
        orch.submit_next_level(handle, args, worker=worker_id)

        call = fake.submit_next_level_args
        assert call[1] == "PYTHON_IMPORT"
        assert call[2] == "REMOTE_TASK_DISPATCHER"
        assert call[6] == [worker_id]
        sidecar = call[7]
        assert len(sidecar.tensors) == 1
        assert sidecar.tensors[0].present
        assert sidecar.tensors[0].desc.owner_worker_id == worker_id

        bare = TaskArgs()
        bare.add_tensor(_local_ref(0x1234, (1,), DataType.UINT8), TensorArgType.INPUT)
        orch.submit_next_level(handle, bare, worker=worker_id)

        bare_sidecar = fake.submit_next_level_args[7]
        assert len(bare_sidecar.tensors) == 1
        assert bare_sidecar.tensors[0] is None
    finally:
        worker.close()


def test_submit_sub_rejects_remote_tensor_ref_sidecar():
    class FakeCOrchestrator:
        def __init__(self):
            self.called = False

        def submit_sub(self, *args):
            self.called = True

    handle = CallableHandle("sha256:" + "00" * 32, "PYTHON_IMPORT", "LOCAL_PYTHON")
    fake = FakeCOrchestrator()
    orch = Orchestrator(fake)  # type: ignore[arg-type]
    args = TaskArgs()
    args.add_tensor(
        RemoteTensorRef.host_inline(b"abcd", shape=(4,), dtype=DataType.UINT8),
        TensorArgType.INPUT,
    )

    with pytest.raises(TypeError, match="RemoteTensorRef.*NEXT_LEVEL"):
        orch.submit_sub(handle, args)

    assert not fake.called


def test_submit_sub_group_rejects_remote_tensor_ref_sidecar():
    class FakeCOrchestrator:
        def __init__(self):
            self.called = False

        def submit_sub_group(self, *args):
            self.called = True

    handle = CallableHandle("sha256:" + "00" * 32, "PYTHON_IMPORT", "LOCAL_PYTHON")
    fake = FakeCOrchestrator()
    orch = Orchestrator(fake)  # type: ignore[arg-type]
    local_args = TaskArgs()
    remote_args = TaskArgs()
    remote_args.add_tensor(
        RemoteTensorRef.host_inline(b"abcd", shape=(4,), dtype=DataType.UINT8),
        TensorArgType.INPUT,
    )

    with pytest.raises(TypeError, match="RemoteTensorRef.*NEXT_LEVEL"):
        orch.submit_sub_group(handle, [local_args, remote_args])

    assert not fake.called


@pytest.mark.parametrize("acquire_committed", [False, True])
def test_remote_slot_ref_journal_cleans_both_sides_of_acquire_boundary(monkeypatch, acquire_committed):
    class FakeTensorSidecar:
        present = True

        def __init__(self, handle):
            self.handle = handle

    class FakeRemoteSidecar:
        def __init__(self, *handles):
            self.tensors = tuple(FakeTensorSidecar(handle) for handle in handles)

    worker = Worker(level=4, num_sub_workers=0)
    remote_buf = _remote_allocation(worker)
    resources = worker_mod._RunResources()
    worker._building_run_resources = resources
    real_acquire = RemoteBufferHandle._acquire_slot_ref
    interrupt = SystemExit("slot-ref acquire boundary")

    def interrupt_acquire(handle, token):
        if acquire_committed:
            real_acquire(handle, token)
        raise interrupt

    monkeypatch.setattr(RemoteBufferHandle, "_acquire_slot_ref", interrupt_acquire)

    with pytest.raises(SystemExit) as caught:
        worker._adopt_remote_sidecar_refs([FakeRemoteSidecar(remote_buf)])

    assert caught.value is interrupt
    assert remote_buf._live_slot_refs == int(acquire_committed)
    assert len(resources.remote_slot_refs) == 1
    assert resources.requires_ordered_cleanup

    worker._release_active_remote_slot_refs(resources)
    assert remote_buf._live_slot_refs == 0
    assert resources.remote_slot_refs == []


def test_remote_submit_keeps_slot_ref_after_native_commit_boundary_interrupt():
    interrupt = SystemExit("after native slot commit")

    class FakeCOrchestrator:
        committed = False

        def submit_next_level(self, *args):
            self.committed = True
            raise interrupt

    worker = Worker(level=4, num_sub_workers=0)
    resources = worker_mod._RunResources()
    worker._building_run_resources = resources
    try:
        (worker_id,) = _configure_direct_workers(worker)
        handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=[worker_id])
        fake = FakeCOrchestrator()
        orch = Orchestrator(fake, worker=worker)  # type: ignore[arg-type]
        remote_buf = _remote_allocation(worker, worker_id)
        args = TaskArgs()
        args.add_tensor(RemoteTensorRef(remote_buf, shape=(4,), dtype=DataType.UINT8), TensorArgType.INPUT)

        with pytest.raises(SystemExit) as caught:
            orch.submit_next_level(handle, args, worker=worker_id)

        assert caught.value is interrupt
        assert fake.committed
        assert remote_buf._live_slot_refs == 1
        assert len(resources.remote_slot_refs) == 1

        worker._release_active_remote_slot_refs(resources)
        assert remote_buf._live_slot_refs == 0
        assert resources.remote_slot_refs == []
    finally:
        worker._building_run_resources = None
        worker._release_active_remote_slot_refs(resources)
        worker.close()


def test_remote_group_submit_keeps_all_slot_refs_after_native_commit_boundary_interrupt():
    interrupt = SystemExit("after native group slot commit")

    class FakeCOrchestrator:
        committed = False

        def submit_next_level_group(self, *args):
            self.committed = True
            raise interrupt

    worker = Worker(level=4, num_sub_workers=0)
    resources = worker_mod._RunResources()
    worker._building_run_resources = resources
    try:
        worker_ids = list(_configure_direct_workers(worker, 2))
        handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=worker_ids)
        fake = FakeCOrchestrator()
        orch = Orchestrator(fake, worker=worker)  # type: ignore[arg-type]
        remote_bufs = [_remote_allocation(worker, worker_id, buffer_id=i + 1) for i, worker_id in enumerate(worker_ids)]
        args_list = []
        for remote_buf in remote_bufs:
            args = TaskArgs()
            args.add_tensor(RemoteTensorRef(remote_buf, shape=(4,), dtype=DataType.UINT8), TensorArgType.INPUT)
            args_list.append(args)

        with pytest.raises(SystemExit) as caught:
            orch.submit_next_level_group(handle, args_list, workers=worker_ids)

        assert caught.value is interrupt
        assert fake.committed
        assert [remote_buf._live_slot_refs for remote_buf in remote_bufs] == [1, 1]
        assert len(resources.remote_slot_refs) == 2

        worker._release_active_remote_slot_refs(resources)
        assert [remote_buf._live_slot_refs for remote_buf in remote_bufs] == [0, 0]
        assert resources.remote_slot_refs == []
    finally:
        worker._building_run_resources = None
        worker._release_active_remote_slot_refs(resources)
        worker.close()


@pytest.mark.parametrize(
    ("tag", "access_flags"),
    [
        (TensorArgType.OUTPUT, 1),
        (TensorArgType.INOUT, 1),
        (TensorArgType.INPUT, 2),
        (TensorArgType.NO_DEP, 1),
        (TensorArgType.NO_DEP, 2),
    ],
)
def test_remote_callable_submit_rejects_tag_access_mismatch(tag, access_flags):
    class FakeCOrchestrator:
        def submit_next_level(self, *args):
            self.submit_next_level_args = args

    worker = Worker(level=4, num_sub_workers=0)
    try:
        (worker_id,) = _configure_direct_workers(worker)
        handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=[worker_id])
        orch = Orchestrator(FakeCOrchestrator(), worker=worker)  # type: ignore[arg-type]
        remote_buf = RemoteBufferHandle._from_imported_mapping(
            worker_id=worker_id,
            owner_worker_id=worker_id,
            buffer_id=1,
            generation=1,
            import_id=9,
            address_space=RemoteAddressSpace.REMOTE_WINDOW,
            nbytes=4,
            offset=0,
            access_flags=access_flags,
        )
        worker._bind_remote_buffer(remote_buf)
        args = TaskArgs()
        args.add_tensor(RemoteTensorRef(remote_buf, shape=(4,), dtype=DataType.UINT8), tag)

        with pytest.raises(ValueError, match="remote tensor .* access"):
            orch.submit_next_level(handle, args, worker=worker_id)
    finally:
        worker.close()


@pytest.mark.parametrize(
    "tag",
    [
        TensorArgType.INPUT,
        TensorArgType.OUTPUT,
        TensorArgType.OUTPUT_EXISTING,
        TensorArgType.INOUT,
        TensorArgType.NO_DEP,
    ],
)
def test_remote_callable_submit_accepts_readwrite_handle_for_all_tags(tag):
    class FakeCOrchestrator:
        def submit_next_level(self, *args):
            self.submit_next_level_args = args

    worker = Worker(level=4, num_sub_workers=0)
    try:
        (worker_id,) = _configure_direct_workers(worker)
        handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=[worker_id])
        fake = FakeCOrchestrator()
        orch = Orchestrator(fake, worker=worker)  # type: ignore[arg-type]
        remote_buf = RemoteBufferHandle._from_imported_mapping(
            worker_id=worker_id,
            owner_worker_id=worker_id,
            buffer_id=1,
            generation=1,
            import_id=9,
            address_space=RemoteAddressSpace.REMOTE_WINDOW,
            nbytes=4,
            offset=0,
            access_flags=3,
        )
        worker._bind_remote_buffer(remote_buf)
        args = TaskArgs()
        args.add_tensor(RemoteTensorRef(remote_buf, shape=(4,), dtype=DataType.UINT8), tag)

        orch.submit_next_level(handle, args, worker=worker_id)

        assert fake.submit_next_level_args[6] == [worker_id]
    finally:
        worker.close()


def test_remote_callable_submit_intersects_remote_buffer_owner_worker():
    class FakeCOrchestrator:
        def submit_next_level(self, *args):
            self.submit_next_level_args = args

        def submit_next_level_group(self, *args):
            self.submit_next_level_group_args = args

    worker = Worker(level=4, num_sub_workers=0)
    try:
        worker_id0, worker_id1 = _configure_direct_workers(worker, 2)
        handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=[worker_id0, worker_id1])
        fake = FakeCOrchestrator()
        orch = Orchestrator(fake, worker=worker)  # type: ignore[arg-type]

        buf = _remote_allocation(worker, worker_id1, nbytes=16)
        args = TaskArgs()
        args.add_tensor(RemoteTensorRef(buf, shape=(4,), dtype=DataType.UINT8), TensorArgType.INPUT)
        orch.submit_next_level(handle, args, worker=worker_id1)

        assert fake.submit_next_level_args[6] == [worker_id1]
    finally:
        worker.close()


def test_remote_callable_submit_rejects_remote_buffer_outside_callable_workers():
    class FakeCOrchestrator:
        def submit_next_level(self, *args):
            self.submit_next_level_args = args

        def submit_next_level_group(self, *args):
            self.submit_next_level_group_args = args

    worker = Worker(level=4, num_sub_workers=0)
    try:
        worker_id0, worker_id1 = _configure_direct_workers(worker, 2)
        handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=[worker_id0])
        fake = FakeCOrchestrator()
        orch = Orchestrator(fake, worker=worker)  # type: ignore[arg-type]

        buf = _remote_allocation(worker, worker_id1, nbytes=16)
        args = TaskArgs()
        args.add_tensor(RemoteTensorRef(buf, shape=(4,), dtype=DataType.UINT8), TensorArgType.INPUT)

        with pytest.raises(ValueError, match="no eligible remote worker"):
            orch.submit_next_level(handle, args, worker=worker_id0)
    finally:
        worker.close()


def test_remote_callable_group_submit_intersects_each_member_worker_set():
    class FakeCOrchestrator:
        def submit_next_level(self, *args):
            self.submit_next_level_args = args

        def submit_next_level_group(self, *args):
            self.submit_next_level_group_args = args

    worker = Worker(level=4, num_sub_workers=0)
    try:
        worker_id0, worker_id1 = _configure_direct_workers(worker, 2)
        handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=[worker_id0, worker_id1])
        fake = FakeCOrchestrator()
        orch = Orchestrator(fake, worker=worker)  # type: ignore[arg-type]

        buf0 = _remote_allocation(worker, worker_id0, nbytes=16)
        buf1 = _remote_allocation(worker, worker_id1, buffer_id=2, nbytes=16)
        args0 = TaskArgs()
        args0.add_tensor(RemoteTensorRef(buf0, shape=(4,), dtype=DataType.UINT8), TensorArgType.INPUT)
        args1 = TaskArgs()
        args1.add_tensor(RemoteTensorRef(buf1, shape=(4,), dtype=DataType.UINT8), TensorArgType.INPUT)
        orch.submit_next_level_group(handle, [args0, args1], workers=[worker_id0, worker_id1])

        assert fake.submit_next_level_group_args[6] == [[worker_id0], [worker_id1]]
    finally:
        worker.close()


@pytest.mark.direct_mpi
def test_direct_mpi_imported_buffer_runs_on_peer_worker(require_mpi, capfd):
    require_mpi(native=True, default_mpich=True)
    worker = Worker(
        level=4, platform="a2a3sim", deployment={"children": [{"num_sub_workers": 1}, {"num_sub_workers": 1}]}
    )
    owner_worker_id, peer_worker_id = worker._mpi_direct_worker_ids
    try:
        handle = worker.register(
            RemoteCallable("tests.ut.py.test_callable_identity:_remote_increment_u8_orch"),
            workers=[peer_worker_id],
        )
        worker.init()

        owner_buf = worker.remote_malloc(worker=owner_worker_id, nbytes=8)
        src = (ctypes.c_ubyte * 8)(10, 11, 12, 13, 14, 15, 16, 17)
        worker.remote_copy_to(owner_buf, src, 8)
        exported = worker.remote_export(owner_buf, offset=2, nbytes=6, access="readwrite")
        peer_buf = worker.remote_import(exported, worker=peer_worker_id)

        def parent_orch(orch, _args, cfg):
            task_args = TaskArgs()
            task_args.add_tensor(
                RemoteTensorRef(peer_buf, offset=1, shape=(4,), dtype=DataType.UINT8),
                TensorArgType.INOUT,
            )
            orch.submit_next_level(handle, task_args, cfg, worker=peer_worker_id)

        worker.run(parent_orch)

        worker.remote_release_import(peer_buf)
        dst = (ctypes.c_ubyte * 8)()
        worker.remote_copy_from(owner_buf, dst, 8)
        assert list(dst) == [10, 11, 12, 14, 15, 16, 17, 17]
        worker.remote_free(owner_buf)
    finally:
        worker.close()
    assert "resource_tracker" not in capfd.readouterr().err


def _make_remote_import_test_values(worker):
    owner = _remote_allocation(worker)
    exported = RemoteBufferExport._from_remote_export(
        owner_worker_id=0,
        buffer_id=1,
        generation=1,
        address_space=RemoteAddressSpace.REMOTE_WINDOW,
        offset=0,
        nbytes=4,
        export_id=1,
        remote_addr=0,
        rkey_or_token=1,
        ub_ldst_va=0,
        access_flags=3,
        transport_profile="sim",
        _owner_handle=owner,
        worker_owner_id=worker._owner_id,
    )
    return owner, exported


def _make_remote_import_test_handle(worker, owner):
    owner._acquire_import_ref()
    imported = RemoteBufferHandle._from_imported_mapping(
        worker_id=0,
        owner_worker_id=0,
        buffer_id=1,
        generation=1,
        import_id=7,
        address_space=RemoteAddressSpace.REMOTE_WINDOW,
        nbytes=4,
        offset=0,
        owner_handle_ref=owner,
    )
    return worker._bind_remote_buffer(imported)


def _start_fake_remote_worker(worker, fake):
    (worker_id,) = worker._mpi_direct_worker_ids
    worker._worker = fake
    worker._lifecycle = worker_mod._Lifecycle.READY
    return worker_id


def test_remote_owner_free_waits_for_import_release():
    worker = Worker(level=4, num_sub_workers=0)
    _, importer_worker_id = _configure_direct_workers(worker, 2)
    owner, exported = _make_remote_import_test_values(worker)

    class FakeRemoteWorker:
        def remote_import(self, *args):
            return (1, 0, 1, 1, 7, int(RemoteAddressSpace.REMOTE_WINDOW), 4, 0, 0, 7, 0, 3)

        def remote_release_import(self, *args):
            self.released = args

        def remote_free(self, *args):
            self.freed = args

    fake = FakeRemoteWorker()
    fake.released = None
    fake.freed = None
    worker._worker = fake
    worker._lifecycle = worker_mod._Lifecycle.READY

    imported = worker.remote_import(exported, worker=importer_worker_id)
    worker.remote_free(owner)
    assert owner.released
    assert fake.freed is None
    assert worker._pending_remote_buffer_frees == [owner]

    worker.remote_release_import(imported)
    assert fake.released == (1, 0, 1, 1, 7)
    assert fake.freed == (0, 1, 1)
    assert worker._pending_remote_buffer_frees == []


def test_remote_import_pins_owner_and_retains_it_after_ambiguous_transport_error():
    worker = Worker(level=4, num_sub_workers=0)
    (worker_id,) = _configure_direct_workers(worker)
    owner, exported = _make_remote_import_test_values(worker)

    class FailingRemoteWorker:
        def __init__(self):
            self.owner_ref_seen = None

        def remote_import(self, *args):
            self.owner_ref_seen = owner._live_import_refs
            raise RuntimeError("import failed")

    fake = FailingRemoteWorker()
    worker._worker = fake  # type: ignore[assignment]
    worker._lifecycle = worker_mod._Lifecycle.READY

    with pytest.raises(RuntimeError, match="import failed"):
        worker.remote_import(exported, worker=worker_id)

    assert fake.owner_ref_seen == 1
    assert owner._live_import_refs == 1
    assert worker._ordered_cleanup_error is not None


def test_remote_import_interrupt_after_owner_pin_retires_the_pin(monkeypatch):
    worker = Worker(level=4, num_sub_workers=0)
    _configure_direct_workers(worker)
    owner, exported = _make_remote_import_test_values(worker)

    class FakeRemoteWorker:
        def __init__(self):
            self.import_calls = 0

        def remote_import(self, *args):
            self.import_calls += 1
            raise AssertionError("transport must not start after the acquisition interruption")

    fake = FakeRemoteWorker()
    worker_id = _start_fake_remote_worker(worker, fake)
    interrupt = KeyboardInterrupt("after owner reference acquisition")
    helper_calls = 0

    def interrupt_after_acquire(items, target, **_kwargs):
        nonlocal helper_calls
        helper_calls += 1
        for item in items:
            target(item)
        if helper_calls == 1:
            raise interrupt

    monkeypatch.setattr(worker_mod, "_start_and_join_threads", interrupt_after_acquire)

    with pytest.raises(KeyboardInterrupt) as caught:
        worker.remote_import(exported, worker=worker_id)

    assert caught.value is interrupt
    assert fake.import_calls == 0
    assert owner._live_import_refs == 0
    assert worker._ordered_cleanup_error is None


def test_remote_import_owner_pin_token_recovers_an_acquire_error_after_mutation(monkeypatch):
    worker = Worker(level=4, num_sub_workers=0)
    _configure_direct_workers(worker)
    owner, exported = _make_remote_import_test_values(worker)
    interrupt = KeyboardInterrupt("owner acquire failed after mutation")
    real_acquire = RemoteBufferHandle._acquire_import_ref

    def acquire_then_interrupt(handle, token=None):
        real_acquire(handle, token)
        raise interrupt

    class FakeRemoteWorker:
        def remote_import(self, *args):
            raise AssertionError("transport must not start after the acquisition error")

    worker_id = _start_fake_remote_worker(worker, FakeRemoteWorker())
    monkeypatch.setattr(RemoteBufferHandle, "_acquire_import_ref", acquire_then_interrupt)

    with pytest.raises(KeyboardInterrupt) as caught:
        worker.remote_import(exported, worker=worker_id)

    assert caught.value is interrupt
    assert owner._live_import_refs == 0
    assert worker._ordered_cleanup_error is None


def test_remote_import_completion_without_descriptor_retains_owner_and_poisons():
    worker = Worker(level=4, num_sub_workers=0)
    _configure_direct_workers(worker)
    owner, exported = _make_remote_import_test_values(worker)

    class FakeRemoteWorker:
        def remote_import(self, *args):
            return None

    worker_id = _start_fake_remote_worker(worker, FakeRemoteWorker())

    with pytest.raises(RuntimeError, match="returned no import descriptor"):
        worker.remote_import(exported, worker=worker_id)

    assert owner._live_import_refs == 1
    assert worker._ordered_cleanup_error is not None


def test_remote_import_releases_remote_mapping_when_handle_build_fails(monkeypatch):
    worker = Worker(level=4, num_sub_workers=0)
    (worker_id,) = _configure_direct_workers(worker)
    owner, exported = _make_remote_import_test_values(worker)

    class FakeRemoteWorker:
        def __init__(self):
            self.released = None

        def remote_import(self, *args):
            return (0, 0, 1, 1, 7, int(RemoteAddressSpace.REMOTE_WINDOW), 4, 0, 0, 7, 0, 3)

        def remote_release_import(self, *args):
            self.released = args

    def fail_from_imported_mapping(**kwargs):
        raise RuntimeError("handle build failed")

    fake = FakeRemoteWorker()
    worker._worker = fake  # type: ignore[assignment]
    worker._lifecycle = worker_mod._Lifecycle.READY
    monkeypatch.setattr(RemoteBufferHandle, "_from_imported_mapping", staticmethod(fail_from_imported_mapping))

    with pytest.raises(RuntimeError, match="handle build failed"):
        worker.remote_import(exported, worker=worker_id)

    assert fake.released == (0, 0, 1, 1, 7)
    assert owner._live_import_refs == 0


def test_remote_import_rolls_back_a_mapping_published_before_caller_interruption(monkeypatch):
    worker = Worker(level=4, num_sub_workers=0)
    (worker_id,) = _configure_direct_workers(worker)
    owner, exported = _make_remote_import_test_values(worker)

    class FakeRemoteWorker:
        def __init__(self):
            self.import_calls = 0
            self.release_calls = 0

        def remote_import(self, *args):
            self.import_calls += 1
            return (0, 0, 1, 1, 7, int(RemoteAddressSpace.REMOTE_WINDOW), 4, 0, 0, 7, 0, 3)

        def remote_release_import(self, *args):
            self.release_calls += 1

    fake = FakeRemoteWorker()
    worker._worker = fake  # type: ignore[assignment]
    worker._lifecycle = worker_mod._Lifecycle.READY
    interrupt = KeyboardInterrupt("after remote import returned")
    helper_calls = 0

    def interrupt_after_import_target(items, target, **_kwargs):
        nonlocal helper_calls
        helper_calls += 1
        for item in items:
            target(item)
        if helper_calls == 2:
            raise interrupt

    monkeypatch.setattr(worker_mod, "_start_and_join_threads", interrupt_after_import_target)

    with pytest.raises(KeyboardInterrupt) as caught:
        worker.remote_import(exported, worker=worker_id)

    assert caught.value is interrupt
    assert fake.import_calls == 1
    assert fake.release_calls == 1
    assert owner._live_import_refs == 0
    assert worker._ordered_cleanup_error is None


def test_direct_import_release_publishes_completion_before_caller_interruption(monkeypatch):
    worker = Worker(level=4, num_sub_workers=0)
    _configure_direct_workers(worker)
    owner, _exported = _make_remote_import_test_values(worker)
    imported = _make_remote_import_test_handle(worker, owner)

    class FakeRemoteWorker:
        def __init__(self):
            self.release_calls = 0

        def remote_release_import(self, *args):
            self.release_calls += 1

    fake = FakeRemoteWorker()
    worker._worker = fake  # type: ignore[assignment]
    worker._lifecycle = worker_mod._Lifecycle.READY
    interrupt = KeyboardInterrupt("after remote release returned")
    helper_calls = 0

    def interrupt_after_first_target(items, target, **_kwargs):
        nonlocal helper_calls
        helper_calls += 1
        for item in items:
            target(item)
        if helper_calls == 1:
            raise interrupt

    monkeypatch.setattr(worker_mod, "_start_and_join_threads", interrupt_after_first_target)

    with pytest.raises(KeyboardInterrupt) as caught:
        worker.remote_release_import(imported)

    assert caught.value is interrupt
    assert fake.release_calls == 1
    assert imported.released
    assert imported._owner_handle_ref is None
    assert owner._live_import_refs == 0
    assert worker._pending_remote_import_releases == []
    worker._flush_pending_remote_frees()
    worker.remote_release_import(imported)
    assert fake.release_calls == 1


def test_concurrent_direct_import_releases_send_one_rpc(monkeypatch):
    worker = Worker(level=4, num_sub_workers=0)
    _configure_direct_workers(worker)
    owner, _exported = _make_remote_import_test_values(worker)
    imported = _make_remote_import_test_handle(worker, owner)

    class FakeRemoteWorker:
        def __init__(self):
            self.release_calls = 0

        def remote_release_import(self, *args):
            self.release_calls += 1

    fake = FakeRemoteWorker()
    _start_fake_remote_worker(worker, fake)
    barrier = threading.Barrier(2)
    real_operation_lease = worker._operation_lease

    @contextlib.contextmanager
    def synchronized_operation_lease(api):
        with real_operation_lease(api):
            barrier.wait(timeout=5)
            yield

    monkeypatch.setattr(worker, "_operation_lease", synchronized_operation_lease)
    errors = []

    def release_import():
        try:
            worker.remote_release_import(imported)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=release_import) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert all(not thread.is_alive() for thread in threads)
    assert errors == []
    assert fake.release_calls == 1
    assert owner._live_import_refs == 0


def test_concurrent_direct_owner_frees_send_one_rpc(monkeypatch):
    worker = Worker(level=4, num_sub_workers=0)
    _configure_direct_workers(worker)
    owner, _exported = _make_remote_import_test_values(worker)

    class FakeRemoteWorker:
        def __init__(self):
            self.free_calls = 0

        def remote_free(self, *args):
            self.free_calls += 1

    fake = FakeRemoteWorker()
    _start_fake_remote_worker(worker, fake)
    barrier = threading.Barrier(2)
    real_operation_lease = worker._operation_lease

    @contextlib.contextmanager
    def synchronized_operation_lease(api):
        with real_operation_lease(api):
            barrier.wait(timeout=5)
            yield

    monkeypatch.setattr(worker, "_operation_lease", synchronized_operation_lease)
    errors = []

    def free_owner():
        try:
            worker.remote_free(owner)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=free_owner) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert all(not thread.is_alive() for thread in threads)
    assert errors == []
    assert fake.free_calls == 1


def test_owner_free_is_durably_published_before_rpc():
    worker = Worker(level=4, num_sub_workers=0)
    _configure_direct_workers(worker)
    owner, _exported = _make_remote_import_test_values(worker)

    class FakeRemoteWorker:
        def __init__(self):
            self.free_calls = 0

        def remote_free(self, *args):
            assert owner.released
            assert worker._pending_remote_buffer_frees == [owner]
            self.free_calls += 1

    fake = FakeRemoteWorker()
    _start_fake_remote_worker(worker, fake)

    worker.remote_free(owner)

    assert fake.free_calls == 1
    assert worker._pending_remote_buffer_frees == []


def test_failed_owner_free_can_be_retried_explicitly():
    worker = Worker(level=4, num_sub_workers=0)
    _configure_direct_workers(worker)
    owner, _exported = _make_remote_import_test_values(worker)

    class FakeRemoteWorker:
        def __init__(self):
            self.free_calls = 0

        def remote_free(self, *args):
            self.free_calls += 1
            if self.free_calls == 1:
                raise RuntimeError("transient free failure")

    fake = FakeRemoteWorker()
    _start_fake_remote_worker(worker, fake)

    with pytest.raises(RuntimeError, match="transient free failure"):
        worker.remote_free(owner)

    assert owner.released
    assert worker._pending_remote_buffer_frees == [owner]

    worker.remote_free(owner)
    worker.remote_free(owner)

    assert fake.free_calls == 2
    assert worker._pending_remote_buffer_frees == []


def test_owner_free_flush_cannot_miss_half_published_debt(monkeypatch):
    worker = Worker(level=4, num_sub_workers=0)
    _configure_direct_workers(worker)
    owner, _exported = _make_remote_import_test_values(worker)
    slot_ref_token = owner._acquire_slot_ref()
    mark_entered = threading.Event()
    allow_mark = threading.Event()
    flush_lock_attempted = threading.Event()

    class FakeRemoteWorker:
        def __init__(self):
            self.free_calls = 0

        def remote_free(self, *args):
            self.free_calls += 1

    fake = FakeRemoteWorker()
    _start_fake_remote_worker(worker, fake)
    real_mark_released = RemoteBufferHandle._mark_released
    real_release_lock = worker._remote_import_release_mu

    class ObservedReleaseLock:
        def __enter__(self):
            if threading.current_thread().name == "owner-free-flusher":
                flush_lock_attempted.set()
            real_release_lock.acquire()
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            real_release_lock.release()

    monkeypatch.setattr(worker, "_remote_import_release_mu", ObservedReleaseLock())

    def blocked_mark_released(handle):
        if handle is owner:
            mark_entered.set()
            allow_mark.wait(timeout=5)
        real_mark_released(handle)

    monkeypatch.setattr(RemoteBufferHandle, "_mark_released", blocked_mark_released)
    errors = []

    def publish():
        try:
            worker.remote_free(owner)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def retire_and_flush():
        try:
            owner._release_slot_ref(slot_ref_token)
            worker._flush_pending_remote_frees()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    publisher = threading.Thread(target=publish)
    publisher.start()
    assert mark_entered.wait(timeout=5)
    flusher = threading.Thread(target=retire_and_flush, name="owner-free-flusher")
    flusher.start()
    assert flush_lock_attempted.wait(timeout=5)
    assert fake.free_calls == 0
    allow_mark.set()
    publisher.join(timeout=5)
    flusher.join(timeout=5)

    assert not publisher.is_alive()
    assert not flusher.is_alive()
    assert errors == []
    assert fake.free_calls == 1
    assert worker._pending_remote_buffer_frees == []


def test_import_release_flush_cannot_observe_half_published_state(monkeypatch):
    worker = Worker(level=4, num_sub_workers=0)
    _configure_direct_workers(worker)
    owner, _exported = _make_remote_import_test_values(worker)
    imported = _make_remote_import_test_handle(worker, owner)
    mark_entered = threading.Event()
    allow_mark = threading.Event()
    flush_lock_attempted = threading.Event()
    rpc_started = threading.Event()

    class FakeRemoteWorker:
        def __init__(self):
            self.release_calls = 0

        def remote_release_import(self, *args):
            self.release_calls += 1
            rpc_started.set()

    fake = FakeRemoteWorker()
    _start_fake_remote_worker(worker, fake)
    real_mark_released = RemoteBufferHandle._mark_released
    real_release_lock = worker._remote_import_release_mu

    class ObservedReleaseLock:
        def __enter__(self):
            if threading.current_thread().name == "import-release-flusher":
                flush_lock_attempted.set()
            real_release_lock.acquire()
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            real_release_lock.release()

    monkeypatch.setattr(worker, "_remote_import_release_mu", ObservedReleaseLock())

    def blocked_mark_released(handle):
        if handle is imported:
            mark_entered.set()
            allow_mark.wait(timeout=5)
        real_mark_released(handle)

    monkeypatch.setattr(RemoteBufferHandle, "_mark_released", blocked_mark_released)
    errors = []

    def publish():
        try:
            worker._publish_pending_remote_import_release(
                imported,
                worker_mod._PendingRemoteImportReleaseState(owner_ref=owner),
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def flush():
        try:
            worker._flush_pending_remote_frees()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    publisher = threading.Thread(target=publish)
    publisher.start()
    assert mark_entered.wait(timeout=5)
    flusher = threading.Thread(target=flush, name="import-release-flusher")
    flusher.start()
    assert flush_lock_attempted.wait(timeout=5)
    assert not rpc_started.is_set()
    allow_mark.set()
    publisher.join(timeout=5)
    flusher.join(timeout=5)

    assert not publisher.is_alive()
    assert not flusher.is_alive()
    assert errors == []
    assert fake.release_calls == 1
    assert owner._live_import_refs == 0


def test_import_release_reply_loss_is_poisoned_and_never_replayed():
    worker = Worker(level=4, num_sub_workers=0)
    _configure_direct_workers(worker)
    owner, _exported = _make_remote_import_test_values(worker)
    imported = _make_remote_import_test_handle(worker, owner)

    class FakeRemoteWorker:
        def __init__(self):
            self.release_calls = 0

        def remote_release_import(self, *args):
            self.release_calls += 1
            raise RuntimeError("release reply lost")

    fake = FakeRemoteWorker()
    _start_fake_remote_worker(worker, fake)

    with pytest.raises(RuntimeError, match="release reply lost"):
        worker.remote_release_import(imported)

    assert fake.release_calls == 1
    assert owner._live_import_refs == 1
    assert worker._ordered_cleanup_error is not None
    assert worker._pending_remote_import_releases == [imported]

    with pytest.raises(RuntimeError, match="release reply lost"):
        worker._flush_pending_remote_frees()

    assert fake.release_calls == 1
    assert owner._live_import_refs == 1


def test_remote_import_rejects_cross_worker_or_stale_export():
    worker = Worker(level=4, num_sub_workers=0)
    (worker_id,) = _configure_direct_workers(worker)

    owner = _remote_allocation(worker)

    def make_export(*, worker_owner_id=None, generation=1):
        return RemoteBufferExport._from_remote_export(
            owner_worker_id=0,
            buffer_id=1,
            generation=generation,
            address_space=RemoteAddressSpace.REMOTE_WINDOW,
            offset=0,
            nbytes=4,
            export_id=1,
            remote_addr=0,
            rkey_or_token=1,
            ub_ldst_va=0,
            access_flags=3,
            transport_profile="sim",
            _owner_handle=owner,
            worker_owner_id=worker_owner_id,
        )

    with pytest.raises(ValueError, match="forged"):
        worker.remote_import(make_export(), worker=worker_id)
    with pytest.raises(ValueError, match="different Worker"):
        worker.remote_import(make_export(worker_owner_id="other-worker"), worker=worker_id)

    with pytest.raises(ValueError, match="differs from its owner"):
        worker.remote_import(make_export(worker_owner_id=worker._owner_id, generation=2), worker=worker_id)

    exported = make_export(worker_owner_id=worker._owner_id)
    owner._mark_released()
    with pytest.raises(ValueError, match="stale"):
        worker.remote_import(exported, worker=worker_id)


def test_remote_pending_free_is_retained_when_control_fails():
    class FailingRemoteWorker:
        def remote_free(self, *args):
            raise RuntimeError("free failed")

    worker = Worker(level=4, num_sub_workers=0)
    _configure_direct_workers(worker)
    owner = _remote_allocation(worker)
    owner._mark_released()
    worker._worker = FailingRemoteWorker()  # type: ignore[assignment]
    worker._lifecycle = worker_mod._Lifecycle.READY
    worker._pending_remote_buffer_frees = [owner]

    # Retained for a retry, and reported: this runs inside a run's fence-owned
    # cleanup, where returning normally publishes the run as cleanly finished
    # over a remote allocation it still owns.
    with pytest.raises(RuntimeError, match="remain owed"):
        worker._flush_pending_remote_frees()

    assert worker._pending_remote_buffer_frees == [owner]


def test_remote_dispatcher_manifest_rejects_hashid_target_mismatch():
    manifest = {
        "remote_task_dispatcher": [
            {
                "hashid": "sha256:" + "0" * 64,
                "kind": "PYTHON_IMPORT",
                "target_registry": "REMOTE_TASK_DISPATCHER",
                "target": _REMOTE_NOOP_ORCH_TARGET,
            }
        ]
    }

    with pytest.raises(ValueError, match="hashid"):
        _install_manifest_dispatcher_registry(manifest)


def test_remote_dispatcher_manifest_rejects_malformed_hashid():
    manifest = {
        "remote_task_dispatcher": [
            {
                "hashid": "sha256:ABC",
                "kind": "PYTHON_IMPORT",
                "target_registry": "REMOTE_TASK_DISPATCHER",
                "target": "tests.ut.py.test_callable_identity:_remote_noop_orch",
            }
        ]
    }

    with pytest.raises(ValueError, match="HASHID_FORMAT_INVALID"):
        _install_manifest_dispatcher_registry(manifest)


def test_remote_dispatcher_manifest_rejects_duplicate_hashid():
    entry = {
        "hashid": _REMOTE_NOOP_ORCH_HASHID,
        "kind": "PYTHON_IMPORT",
        "target_registry": "REMOTE_TASK_DISPATCHER",
        "target": _REMOTE_NOOP_ORCH_TARGET,
    }
    manifest = {"remote_task_dispatcher": [entry, dict(entry)]}

    with pytest.raises(ValueError, match="duplicate hashid"):
        _install_manifest_dispatcher_registry(manifest)


def test_worker_remote_memory_api_returns_opaque_handle_and_routes_controls():
    class FakeRemoteCWorker:
        def __init__(self):
            self.calls = []

        def remote_malloc(self, worker_id, size):
            self.calls.append(("malloc", worker_id, size))
            return (worker_id, 7, 1, int(RemoteAddressSpace.REMOTE_DEVICE), size, 0xCAFE, 0xBEEF, 0)

        def remote_copy_to(self, worker_id, buffer_id, generation, offset, src, size, handle_nbytes):
            self.calls.append(("copy_to", worker_id, buffer_id, generation, offset, src, size, handle_nbytes))

        def remote_copy_from(self, dst, worker_id, buffer_id, generation, offset, size, handle_nbytes):
            self.calls.append(("copy_from", dst, worker_id, buffer_id, generation, offset, size, handle_nbytes))

        def remote_free(self, worker_id, buffer_id, generation):
            self.calls.append(("free", worker_id, buffer_id, generation))

        def check_control_payloads_retired(self):
            pass

        def close(self):
            self.calls.append(("close",))

    worker = Worker(level=4, num_sub_workers=0)
    (worker_id,) = _configure_direct_workers(worker)
    fake = FakeRemoteCWorker()
    worker._worker = fake  # type: ignore[assignment]
    worker._lifecycle = worker_mod._Lifecycle.READY
    try:
        handle = worker.remote_malloc(worker=worker_id, nbytes=4)
        assert handle.worker_id == worker_id
        assert handle.nbytes == 4
        assert not hasattr(handle, "rkey_or_token")

        src = (ctypes.c_ubyte * 4)(1, 2, 3, 4)
        dst = (ctypes.c_ubyte * 4)()
        worker.remote_copy_to(handle, src, 4)
        worker.remote_copy_from(handle, dst, 4)
        worker.remote_free(handle)

        assert handle.released
        assert fake.calls[:4] == [
            ("malloc", worker_id, 4),
            ("copy_to", worker_id, 7, 1, 0, ctypes.addressof(src), 4, 4),
            ("copy_from", ctypes.addressof(dst), worker_id, 7, 1, 0, 4, 4),
            ("free", worker_id, 7, 1),
        ]
        with pytest.raises(RuntimeError, match="released"):
            worker.remote_copy_to(handle, src, 1)

        deferred = worker.remote_malloc(worker=worker_id, nbytes=8)
        deferred._acquire_slot_ref()
        worker.remote_free(deferred)
        assert deferred.released
        assert ("free", worker_id, 7, 1) in fake.calls
        free_count = fake.calls.count(("free", worker_id, 7, 1))
        deferred._release_slot_ref()
        worker._flush_pending_remote_frees()
        assert fake.calls.count(("free", worker_id, 7, 1)) == free_count + 1
    finally:
        worker.close()


def _l3_with_mpi_chip():
    worker = Worker(level=3, num_sub_workers=0, platform="a2a3sim", runtime="tensormap_and_ringbuffer")
    topology = worker_mod.MpiDirectTopology.from_dict(
        {
            "controller_level": 3,
            "controller_host": "192.0.2.1",
            "controller_platform": "a2a3sim",
            "executor_ranks": [
                {"rank": 1, "worker_id": 0, "host": "192.0.2.2", "level": 2, "platform": "a2a3sim", "device_ids": [0]}
            ],
        }
    )
    hub = worker_mod._MpiDirectTransportHub(MAX_FRAME_BYTES)
    (remote_id,) = worker._configure_mpi_direct(topology, 1, hub, start_progress=lambda: None)
    return worker, remote_id


@pytest.mark.parametrize("operation", ["register", "unregister"])
@pytest.mark.parametrize("kind", ["chip", "nested_python"])
def test_remote_registry_serializes_same_digest(operation, kind, monkeypatch):
    prepared_event = threading.Event()
    allow_commit = threading.Event()
    contender_reached = threading.Event()
    contender_blocked = threading.Event()
    contender_id = None
    controls = []

    def record_control(name):
        controls.append(name)
        if threading.get_ident() == contender_id:
            contender_reached.set()

    class FakeRemoteRegistry:
        def __init__(self):
            self.prepared = set()
            self.ref_count = 0
            self.pause_prepare = False

        def remote_prepare_register(self, worker_id, _registry, _kind, _payload, digest):
            record_control("prepare")
            assert digest not in self.prepared, "overlapping prepares for the same digest"
            self.prepared.add(digest)
            if self.pause_prepare:
                self.pause_prepare = False
                prepared_event.set()
                assert allow_commit.wait(5)
            return _FakeRemoteControlResult(worker_id)

        def remote_commit_register(self, worker_id, _registry, _kind, digest):
            record_control("commit")
            self.prepared.remove(digest)
            self.ref_count += 1
            return _FakeRemoteControlResult(worker_id)

        def remote_unregister(self, worker_id, _registry, _kind, digest):
            record_control("unregister")
            self.prepared.discard(digest)
            self.ref_count -= 1
            return _FakeRemoteControlResult(worker_id)

        def remote_abort_register(self, worker_id, _registry, _kind, digest):
            self.prepared.discard(digest)
            return _FakeRemoteControlResult(worker_id)

        def broadcast_register_all(self, *_args):
            raise AssertionError("Direct MPI must not broadcast mailbox registration")

        def broadcast_unregister_all(self, *_args):
            raise AssertionError("Direct MPI must not broadcast mailbox unregistration")

    if kind == "chip":
        worker, _ = _l3_with_mpi_chip()
        target = ChipCallable.build(signature=[], func_name="x", binary=b"\x01", children=[])
    else:
        worker = Worker(level=4, deployment={"children": [{"num_sub_workers": 1}]})
        assert worker._nested_mpi_subworker_parents() == (0,)
        target = len
    fake = FakeRemoteRegistry()
    worker._worker = fake  # type: ignore[assignment]
    worker._lifecycle = worker_mod._Lifecycle.READY
    previous = worker.register(target) if operation == "unregister" else None
    controls.clear()
    guard_for_digest = worker._callable_transaction_lock

    @contextlib.contextmanager
    def observe_guard(digest):
        lock = guard_for_digest(digest)
        if threading.get_ident() != contender_id:
            with lock:
                yield
            return
        if lock.acquire(blocking=False):
            lock.release()
        else:
            contender_blocked.set()
        contender_reached.set()
        with lock:
            yield

    monkeypatch.setattr(worker, "_callable_transaction_lock", observe_guard)

    def compete():
        nonlocal contender_id
        contender_id = threading.get_ident()
        if previous is not None:
            worker.unregister(previous)
            return None
        return worker.register(target)

    fake.pause_prepare = True
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(worker.register, target)
        try:
            assert prepared_event.wait(5)
            second = executor.submit(compete)
            assert contender_reached.wait(5)
        finally:
            allow_commit.set()
        registered = first.result(timeout=5)
        other = second.result(timeout=5)

    expected = (
        ["prepare", "commit", "prepare", "commit"] if operation == "register" else ["prepare", "commit", "unregister"]
    )
    assert controls == expected
    assert contender_blocked.is_set()
    assert not fake.prepared
    assert registered.digest not in worker._uncertain_hashids
    assert fake.ref_count == (2 if operation == "register" else 1)
    worker.unregister(registered)
    if other is not None:
        assert other.digest == registered.digest
        worker.unregister(other)
    assert fake.ref_count == 0


@pytest.mark.parametrize("failure", ["payload", "prepare", "commit"])
def test_remote_chip_registration_failure_rolls_back_provisional_handle(failure, monkeypatch):
    worker, remote_id = _l3_with_mpi_chip()
    native = MagicMock()
    result = _FakeRemoteControlResult(remote_id)
    native.broadcast_register_all.return_value = []
    native.remote_prepare_register.return_value = result
    native.remote_commit_register.return_value = result
    native.remote_abort_register.return_value = result
    worker._worker = native
    worker._lifecycle = worker_mod._Lifecycle.READY
    chip = ChipCallable.build(signature=[], func_name="x", binary=b"\x01", children=[])
    existing = worker.register(chip)
    digest = existing.digest
    native.reset_mock()

    if failure == "payload":
        error = ValueError
        monkeypatch.setattr(worker, "_mpi_chip_payload", MagicMock(side_effect=ValueError("payload failed")))
    else:
        error = KeyboardInterrupt
        transport = native.remote_prepare_register if failure == "prepare" else native.remote_commit_register
        transport.side_effect = KeyboardInterrupt

    with pytest.raises(error):
        worker.register(chip)

    assert worker._live_handles == {existing._handle_id: digest}
    assert worker._identity_registry[digest].ref_count == 1
    if failure == "payload":
        native.remote_prepare_register.assert_not_called()
        native.remote_abort_register.assert_not_called()
    else:
        native.remote_abort_register.assert_called_once_with(remote_id, "REMOTE_CHIP_WORKER", "CHIP_CALLABLE", digest)
    if failure == "commit":
        assert digest in worker._uncertain_hashids
    else:
        assert worker._resolve_handle(existing).digest == digest


def _race_registry_calls(worker, monkeypatch, first, second):
    """Pause the first control until the contender reaches the lock or returns."""
    entered = threading.Event()
    resume = threading.Event()
    contending = threading.Event()
    transaction_lock = worker._callable_transaction_lock

    def pause():
        entered.set()
        assert resume.wait(5)

    def observe_lock(digest):
        lock = transaction_lock(digest)
        contending.set()
        return lock

    with ThreadPoolExecutor(max_workers=2) as executor:
        pending = executor.submit(first, pause)
        try:
            assert entered.wait(5)
            monkeypatch.setattr(worker, "_callable_transaction_lock", observe_lock)
            contender = executor.submit(second)
            contender.add_done_callback(lambda _: contending.set())
            assert contending.wait(5)
        finally:
            resume.set()
        pending.result(timeout=5)
        return contender.result(timeout=5)


def test_remote_orch_registration_during_final_release_reinstalls_dispatcher(monkeypatch):
    worker = _attached_mpi_l4()
    target = RemoteCallable(_REMOTE_NOOP_ORCH_TARGET)
    old = worker.register(target, workers=[0])
    native = MagicMock()
    native.remote_prepare_register.return_value = _FakeRemoteControlResult(0)
    native.remote_commit_register.return_value = _FakeRemoteControlResult(0)
    worker._worker = native
    worker._lifecycle = worker_mod._Lifecycle.READY

    def release(pause):
        def unregister(*_args):
            pause()
            return _FakeRemoteControlResult(0)

        native.remote_unregister.side_effect = unregister
        worker.unregister(old)

    new = _race_registry_calls(worker, monkeypatch, release, lambda: worker.register(target, workers=[0]))
    native.remote_prepare_register.assert_called_once()
    native.remote_commit_register.assert_called_once()
    assert worker._resolve_handle(new).digest == old.digest
    with pytest.raises(KeyError, match="not live"):
        worker._resolve_handle(old)


@pytest.mark.parametrize("transport", ["mailbox", pytest.param("mpi", marks=pytest.mark.direct_mpi)])
def test_pending_sub_registration_cannot_release_last_reference_of_a_queued_run(monkeypatch, transport, require_mpi):
    if transport == "mpi":
        require_mpi(native=True, default_mpich=True)
    with Worker(level=3, num_sub_workers=1, platform="a2a3sim", l2_transport=transport) as worker:
        handle = worker.register(_py_target)
        worker.init()
        predecessor = worker.submit(lambda *_: None)
        queued = worker.submit(lambda orch, *_: orch.submit_sub(handle), success_predecessor=predecessor)
        broadcast = worker._broadcast_py_control_results

        def duplicate(pause):
            def fail_register(worker_types, sub_cmd, **kwargs):
                if sub_cmd == worker_mod._CTRL_PY_REGISTER:
                    pause()
                    raise RuntimeError("child registration failed")
                return broadcast(worker_types, sub_cmd, **kwargs)

            monkeypatch.setattr(worker, "_broadcast_py_control_results", fail_register)
            with pytest.raises(RuntimeError, match="child registration failed"):
                worker.register(_py_target)

        try:
            with pytest.raises(RuntimeError, match="unretired run"):
                _race_registry_calls(worker, monkeypatch, duplicate, lambda: worker.unregister(handle))
        finally:
            queued.wait()
        worker.unregister(handle)


def test_rejected_submission_does_not_hold_unused_callable_until_wait():
    with Worker(level=3, num_sub_workers=2, l2_transport="mailbox") as worker:
        rejected = worker.register(lambda args: None, workers=[0])
        submitted = worker.register(lambda args: None, workers=[1])
        worker.init()

        def dispatch(orch, args, cfg):
            with pytest.raises(ValueError, match="requires a worker"):
                orch.submit_sub(rejected, worker=1)
            orch.submit_sub(submitted, worker=1)

        run = worker.submit(dispatch)
        try:
            worker.unregister(rejected)
            with pytest.raises(RuntimeError, match="unretired run"):
                worker.unregister(submitted)
        finally:
            run.wait()
        worker.unregister(submitted)


@pytest.mark.parametrize("transport", ["mpi", "mailbox"])
def test_interrupted_chip_unregister_blocks_reuse_and_finishes_other_targets(transport):
    worker = Worker(level=3, device_ids=[0, 1], platform="a2a3sim", l2_transport=transport)
    chip = ChipCallable.build(signature=[], func_name="x", binary=b"\x01", children=[])
    handle = worker.register(chip)
    native = MagicMock()
    native.broadcast_unregister_all.side_effect = KeyboardInterrupt
    native.remote_unregister.side_effect = [KeyboardInterrupt, _FakeRemoteControlResult(1)]
    worker._worker = native
    worker._lifecycle = worker_mod._Lifecycle.READY

    with pytest.raises(KeyboardInterrupt):
        worker.unregister(handle)
    if transport == "mpi":
        assert [call.args[0] for call in native.remote_unregister.call_args_list] == [0, 1]
    with pytest.raises(KeyError, match="not live"):
        worker.unregister(handle)
    with pytest.raises(RuntimeError, match="REGISTER_CLEANUP_UNCERTAIN"):
        worker.register(chip)


@pytest.mark.parametrize("phase", ["duplicate", "rollback"])
def test_interrupted_mailbox_chip_install_blocks_unconfirmed_reuse(phase):
    worker = Worker(level=3, device_ids=[0, 1], platform="a2a3sim", l2_transport="mailbox")
    chip = ChipCallable.build(signature=[], func_name="x", binary=b"\x01", children=[])
    native = MagicMock()
    if phase == "duplicate":
        worker.register(chip)
        native.broadcast_register_all.side_effect = KeyboardInterrupt
    else:
        native.broadcast_register_all.return_value = [
            _FakeRemoteControlResult(0),
            _FakeRemoteControlResult(1, ok=False, error_message="registration failed"),
        ]
        native.control_digest_only.side_effect = KeyboardInterrupt
    worker._worker = native
    worker._lifecycle = worker_mod._Lifecycle.READY

    with pytest.raises(KeyboardInterrupt):
        worker.register(chip)
    native.broadcast_unregister_all.assert_not_called()
    native.broadcast_register_all.side_effect = None
    native.broadcast_register_all.return_value = []
    with pytest.raises(RuntimeError, match="REGISTER_CLEANUP_UNCERTAIN"):
        worker.register(chip)


def test_mpi_chip_unregister_reports_each_unconfirmed_target(capsys):
    worker = Worker(level=3, device_ids=[0, 1], platform="a2a3sim", l2_transport="mpi")
    chip = ChipCallable.build(signature=[], func_name="x", binary=b"\x01", children=[])
    handle = worker.register(chip)
    native = MagicMock()
    native.remote_unregister.side_effect = [
        _FakeRemoteControlResult(0, ok=False, error_message="release rejected"),
        RuntimeError("reply lost"),
    ]
    worker._worker = native
    worker._lifecycle = worker_mod._Lifecycle.READY
    worker.unregister(handle)
    warning = capsys.readouterr().err
    assert "NEXT_LEVEL[0]: release rejected" in warning
    assert "NEXT_LEVEL[1]: RuntimeError: reply lost" in warning


def test_local_chip_unregister_error_blocks_reregistration(capsys):
    worker = Worker(level=3, device_ids=[0], num_sub_workers=0, platform="a2a3sim")
    native = MagicMock()
    native.broadcast_register_all.return_value = []
    native.broadcast_unregister_all.side_effect = RuntimeError("local chip unregister failed")
    worker._worker = native
    worker._lifecycle = worker_mod._Lifecycle.READY
    chip = ChipCallable.build(signature=[], func_name="x", binary=b"\x01", children=[])

    first = worker.register(chip)
    worker.unregister(first)
    with pytest.raises(RuntimeError, match="REGISTER_CLEANUP_UNCERTAIN"):
        worker.register(chip)

    with pytest.raises(RuntimeError, match="REGISTER_CLEANUP_UNCERTAIN"):
        worker._unregister_inner_chip(first.digest, None)
    assert native.broadcast_register_all.call_count == 1
    assert "local chip unregister failed" in capsys.readouterr().err


def test_remote_register_prepare_exception_marks_hash_uncertain():
    class FailingPrepareWorker:
        def remote_prepare_register(self, *args):
            raise RuntimeError("prepare transport failed")

    worker = Worker(level=4, num_sub_workers=0)
    (worker_id,) = _configure_direct_workers(worker)
    worker._lifecycle = worker_mod._Lifecycle.READY
    worker._worker = FailingPrepareWorker()  # type: ignore[assignment]
    digest = hashid_to_digest(_REMOTE_NOOP_ORCH_HASHID)

    with pytest.raises(RuntimeError, match="REGISTER_PARTIAL_FAILURE.*prepare transport failed"):
        worker.register(RemoteCallable(_REMOTE_NOOP_ORCH_TARGET), workers=[worker_id])

    assert digest in worker._uncertain_hashids


def test_remote_register_commit_exception_aborts_prepared_and_marks_uncertain():
    class FailingCommitWorker:
        def __init__(self):
            self.aborted = []

        def remote_prepare_register(self, worker_id, *args):
            return _FakeRemoteControlResult(worker_id)

        def remote_commit_register(self, *args):
            raise RuntimeError("commit transport failed")

        def remote_abort_register(self, worker_id, *args):
            self.aborted.append(worker_id)
            return _FakeRemoteControlResult(worker_id)

    fake = FailingCommitWorker()
    worker = Worker(level=4, num_sub_workers=0)
    (worker_id,) = _configure_direct_workers(worker)
    worker._lifecycle = worker_mod._Lifecycle.READY
    worker._worker = fake  # type: ignore[assignment]
    digest = hashid_to_digest(_REMOTE_NOOP_ORCH_HASHID)

    with pytest.raises(RuntimeError, match="REGISTER_PARTIAL_FAILURE.*commit transport failed"):
        worker.register(RemoteCallable(_REMOTE_NOOP_ORCH_TARGET), workers=[worker_id])

    assert fake.aborted == [worker_id]
    assert digest in worker._uncertain_hashids


def _attached_mpi_l4():
    worker = Worker(level=4, num_sub_workers=0)
    topology = worker_mod.build_l4_mpi_topology(
        {"children": [{"device_ids": [0]}, {"num_sub_workers": 1}, {"device_ids": [1]}]}, platform="a2a3sim"
    )
    worker._configure_mpi_direct(
        worker_mod.MpiDirectTopology.from_dict(topology), 1, worker_mod._MpiDirectTransportHub(MAX_FRAME_BYTES)
    )
    return worker


def _l4_with_failed_chip_cleanup(transport, *, rollback, failed_workers=(0,)):
    native = MagicMock()
    results = [
        _FakeRemoteControlResult(worker_id, ok=worker_id not in failed_workers, error_message="cleanup failed")
        for worker_id in (0, 2)
    ]
    if transport == "mpi":
        worker = _attached_mpi_l4()
        task = worker.register(RemoteCallable(_REMOTE_NOOP_ORCH_TARGET), workers=[0, 2])
        native.remote_prepare_register.return_value = _FakeRemoteControlResult(0)
        native.remote_commit_register.side_effect = [_FakeRemoteControlResult(0), RuntimeError("lost reply")]
        native.remote_unregister.side_effect = results
    else:
        worker = Worker(level=4, num_sub_workers=0)
        for devices in ([0], [], [1]):
            worker.add_worker(Worker(level=3, device_ids=devices, platform="a2a3sim"))
        task = worker.register(lambda orch, args, cfg: None)
        worker._mailbox_chip_targets = (0, 2)
        native.broadcast_control_all.side_effect = [RuntimeError("lost reply"), results] if rollback else [results]

    chip = ChipCallable.build(signature=[], func_name="x", binary=b"\x01", children=[])
    registered = None if rollback else worker.register(chip)
    worker._nested_chip_targets = frozenset((0, 2))
    worker._worker = native
    worker._lifecycle = worker_mod._Lifecycle.READY
    scheduler = MagicMock()
    scheduler._begin_run.return_value = 1
    worker._orch = Orchestrator(scheduler, worker)

    def isolate():
        if registered is not None:
            worker.unregister(registered)
        else:
            with pytest.raises(RuntimeError, match="lost reply"):
                worker.register(chip)

    return worker, scheduler, task, chip, isolate


@pytest.mark.parametrize("transport", ["mpi", "mailbox"])
@pytest.mark.parametrize("rollback", [False, True], ids=["unregister", "rollback"])
def test_l4_interrupted_isolation_finishes_chip_cleanup(monkeypatch, transport, rollback, caplog):
    worker, scheduler, task, chip, isolate = _l4_with_failed_chip_cleanup(transport, rollback=rollback)
    lock = worker._scheduler_admission_lock
    assert isinstance(worker._worker, MagicMock)
    cleanup = worker._worker.remote_unregister if transport == "mpi" else worker._worker.broadcast_control_all

    class InterruptOnce:
        interrupted = False

        def __enter__(self):
            if not self.interrupted:
                cleanup.assert_called()
                self.interrupted = True
                raise KeyboardInterrupt
            lock.acquire()

        def __exit__(self, *_exc):
            lock.release()

    monkeypatch.setattr(worker, "_scheduler_admission_lock", InterruptOnce())
    with caplog.at_level("ERROR", logger="simpler"), pytest.raises(KeyboardInterrupt):
        isolate()
    assert "NEXT_LEVEL[0]: cleanup failed" in caplog.text
    if transport == "mpi":
        assert [call.args[0] for call in cleanup.call_args_list] == [0, 2]
    with pytest.raises(RuntimeError, match="REGISTER_CLEANUP_UNCERTAIN"):
        worker.register(chip)

    def graph(orch, args, cfg):
        with pytest.raises(RuntimeError, match="worker 0 is unavailable"):
            orch.submit_next_level(task, TaskArgs(), worker=0)
        orch.submit_next_level(task, TaskArgs(), worker=2)

    worker.run(graph)
    scheduler.submit_next_level.assert_called_once()


@pytest.mark.parametrize("transport", ["mpi", "mailbox"])
def test_l4_rollback_reports_all_failed_chip_targets(transport, caplog):
    _, _, _, _, isolate = _l4_with_failed_chip_cleanup(transport, rollback=True, failed_workers=(0, 2))
    with caplog.at_level("ERROR", logger="simpler"):
        isolate()
    assert "NEXT_LEVEL[0]" in caplog.text
    assert "NEXT_LEVEL[2]" in caplog.text


def test_l3_mailbox_rollback_reports_cleanup_error(caplog):
    worker = Worker(level=3, device_ids=[0], platform="a2a3sim", l2_transport="mailbox")
    native = MagicMock()
    native.broadcast_register_all.side_effect = RuntimeError("lost reply")
    native.broadcast_unregister_all.return_value = ["NEXT_LEVEL[0]: cleanup timeout"]
    worker._worker = native
    worker._lifecycle = worker_mod._Lifecycle.READY
    chip = ChipCallable.build(signature=[], func_name="x", binary=b"\x01", children=[])
    with caplog.at_level("ERROR", logger="simpler"), pytest.raises(RuntimeError, match="lost reply"):
        worker.register(chip)
    assert "NEXT_LEVEL[0]: cleanup timeout" in caplog.text
    with pytest.raises(RuntimeError, match="REGISTER_CLEANUP_UNCERTAIN"):
        worker.register(chip)


def test_l4_mailbox_rollback_exception_keeps_registration_error(caplog):
    worker, _, _, chip, isolate = _l4_with_failed_chip_cleanup("mailbox", rollback=True)
    assert isinstance(worker._worker, MagicMock)
    worker._worker.broadcast_control_all.side_effect = [RuntimeError("lost reply"), RuntimeError("cleanup timeout")]
    with caplog.at_level("ERROR", logger="simpler"):
        isolate()
    for worker_id in (0, 2):
        assert f"NEXT_LEVEL[{worker_id}]: RuntimeError: cleanup timeout" in caplog.text
    with pytest.raises(RuntimeError, match="REGISTER_CLEANUP_UNCERTAIN"):
        worker.register(chip)


@pytest.mark.parametrize("transport", ["mpi", "mailbox"])
@pytest.mark.parametrize("group", [False, True], ids=["single", "group"])
@pytest.mark.parametrize("rollback", [False, True], ids=["unregister", "rollback"])
def test_l4_rejects_child_isolated_during_submission(monkeypatch, transport, group, rollback):
    worker, scheduler, task, _, isolate = _l4_with_failed_chip_cleanup(transport, rollback=rollback)
    acquire = worker._acquire_child_resources

    def acquire_then_isolate(args, worker_id, **kwargs):
        acquire(args, worker_id, **kwargs)
        if worker_id == 0:
            executor.submit(isolate).result(timeout=5)

    def graph(orch, args, cfg):
        with pytest.raises(RuntimeError, match="worker 0 is unavailable"):
            if group:
                orch.submit_next_level_group(task, [TaskArgs(), TaskArgs()], workers=[0, 2])
            else:
                orch.submit_next_level(task, TaskArgs(), worker=0)
        scheduler.submit_next_level_group.assert_not_called()
        scheduler.submit_next_level.assert_not_called()
        orch.submit_next_level(task, TaskArgs(), worker=2)

    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(worker, "_acquire_child_resources", acquire_then_isolate)
        worker.run(graph)
    scheduler.submit_next_level.assert_called_once()


@pytest.mark.parametrize("transport", ["mpi", "mailbox"])
@pytest.mark.parametrize("group", [False, True], ids=["single", "group"])
def test_l4_rollback_waits_for_native_submission(monkeypatch, transport, group):
    worker, scheduler, task, _, isolate = _l4_with_failed_chip_cleanup(transport, rollback=True)
    lock = worker._scheduler_admission_lock
    contended = threading.Event()

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                contended.set()
                lock.acquire()

        def __exit__(self, *_exc):
            lock.release()

    def submit(*_args):
        start_rollback.set()
        assert contended.wait(5), "rollback did not wait for native submission"
        worker._require_child_available(0)

    def graph(orch, args, cfg):
        if group:
            orch.submit_next_level_group(task, [TaskArgs(), TaskArgs()], workers=[0, 2])
        else:
            orch.submit_next_level(task, TaskArgs(), worker=0)

    def rollback():
        assert start_rollback.wait(5)
        isolate()

    start_rollback = threading.Event()
    monkeypatch.setattr(worker, "_scheduler_admission_lock", ObservedLock())
    scheduler.submit_next_level.side_effect = scheduler.submit_next_level_group.side_effect = submit
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(rollback)
        worker.run(graph)
        pending.result(timeout=5)
    with pytest.raises(RuntimeError, match="worker 0 is unavailable"):
        worker.run(graph)


@pytest.mark.parametrize("failure", ["unregister", "rollback", "interrupt"])
def test_attached_l4_isolates_unconfirmed_chip_cleanup(failure):
    worker = _attached_mpi_l4()
    native = MagicMock()
    native.broadcast_register_all.side_effect = AssertionError("unexpected mailbox registration")
    native.broadcast_unregister_all.side_effect = AssertionError("unexpected mailbox unregistration")
    native.remote_prepare_register.return_value = _FakeRemoteControlResult(0)
    native.remote_commit_register.return_value = _FakeRemoteControlResult(0)

    def release(worker_id, _registry, _kind, digest):
        if worker_id == 0 and failure == "interrupt":
            raise KeyboardInterrupt
        return _FakeRemoteControlResult(worker_id, ok=worker_id != 0, error_message="cleanup failed")

    native.remote_unregister.side_effect = release
    task = worker.register(RemoteCallable(_REMOTE_NOOP_ORCH_TARGET), workers=[0, 2])
    worker._worker = native
    worker._lifecycle = worker_mod._Lifecycle.READY
    chip = ChipCallable.build(signature=[], func_name="x", binary=b"\x01", children=[])
    digest = worker_mod._build_callable_registration(worker, chip).digest
    if failure == "rollback":
        native.remote_commit_register.side_effect = [_FakeRemoteControlResult(0), RuntimeError("lost reply")]
        with pytest.raises(RuntimeError, match="lost reply"):
            worker.register(chip)
    else:
        handle = worker.register(chip)
        if failure == "interrupt":
            with pytest.raises(KeyboardInterrupt):
                worker.unregister(handle)
        else:
            worker.unregister(handle)
        with pytest.raises(KeyError, match="is not live"):
            worker._resolve_handle(handle)

    # The second COMMIT may have taken effect even if its reply was lost.
    assert [call.args for call in native.remote_unregister.call_args_list] == [
        (worker_id, "INNER_L3_WORKER", "CHIP_CALLABLE", digest) for worker_id in (0, 2)
    ]
    assert digest not in worker._identity_registry
    with pytest.raises(RuntimeError, match="REGISTER_CLEANUP_UNCERTAIN"):
        worker.register(chip)
    assert native.remote_prepare_register.call_count == 2

    # The dispatcher may look up any chip digest inside the L3.
    scheduler = MagicMock()
    orch = Orchestrator(scheduler, worker=worker)
    with pytest.raises(RuntimeError, match="worker 0"):
        orch.submit_next_level(task, TaskArgs(), worker=0)
    with pytest.raises(RuntimeError, match="worker 0"):
        orch.submit_next_level_group(task, [TaskArgs(), TaskArgs()], workers=[2, 0])
    scheduler.submit_next_level_group.assert_not_called()
    orch.submit_next_level(task, TaskArgs(), worker=2)
    scheduler.submit_next_level.assert_called_once()


@pytest.mark.parametrize("startup", [True, False])
def test_attached_l4_aborts_prepare_without_releasing_installed_chips(startup):
    worker = _attached_mpi_l4()
    native = MagicMock()

    def prepare(worker_id, _registry, _kind, _payload, digest):
        if not startup:
            assert worker._callable_transaction_lock(digest).locked()
        if worker_id == 2:
            raise RuntimeError("prepare failed")
        return _FakeRemoteControlResult(worker_id)

    native.remote_prepare_register.side_effect = prepare
    native.remote_abort_register.return_value = _FakeRemoteControlResult(0)
    worker._worker = native
    chip = ChipCallable.build(signature=[], func_name="x", binary=b"\x01", children=[])
    if startup:
        worker.register(chip)
    else:
        worker._lifecycle = worker_mod._Lifecycle.READY
    with pytest.raises(RuntimeError, match="prepare failed"):
        if startup:
            worker._publish_initial_mpi_direct_callables()
        else:
            worker.register(chip)
    native.remote_commit_register.assert_not_called()
    native.remote_unregister.assert_not_called()
    assert [call.args[0] for call in native.remote_abort_register.call_args_list] == [0, 2]
    assert not worker._uncertain_hashids


def test_declared_l4_releases_chip_registry_on_last_handle():
    worker = Worker(
        level=4,
        platform="a2a3sim",
        deployment={"children": [{"device_ids": [0]}, {"num_sub_workers": 1}, {"role": "subworker"}]},
    )
    native = MagicMock()
    active = set()
    prepared = set()

    def prepare(worker_id, registry, kind, _payload, digest):
        assert worker_id == 0
        assert (registry, kind) == ("INNER_L3_WORKER", "CHIP_CALLABLE")
        assert digest not in active
        prepared.add(digest)
        return _FakeRemoteControlResult(worker_id)

    def commit(worker_id, registry, kind, digest):
        assert worker_id == 0
        assert (registry, kind) == ("INNER_L3_WORKER", "CHIP_CALLABLE")
        prepared.remove(digest)
        active.add(digest)
        return _FakeRemoteControlResult(worker_id)

    def unregister(worker_id, registry, kind, digest):
        assert worker_id == 0
        assert (registry, kind) == ("INNER_L3_WORKER", "CHIP_CALLABLE")
        active.remove(digest)
        return _FakeRemoteControlResult(worker_id)

    native.remote_prepare_register.side_effect = prepare
    native.remote_commit_register.side_effect = commit
    native.remote_unregister.side_effect = unregister
    native.broadcast_register_all.side_effect = AssertionError("MPI L3 does not accept mailbox registration")
    native.broadcast_unregister_all.side_effect = AssertionError("MPI L3 does not accept mailbox unregistration")
    initial = ChipCallable.build(signature=[], func_name="initial", binary=b"\x01", children=[])
    dynamic = ChipCallable.build(signature=[], func_name="dynamic", binary=b"\x02", children=[])
    first = worker.register(initial)
    duplicate = worker.register(initial)
    worker._worker = native
    worker._publish_initial_mpi_direct_callables()
    worker._lifecycle = worker_mod._Lifecycle.READY
    worker.unregister(first)
    assert active == {first.digest}
    worker.unregister(duplicate)
    assert not active

    handle = worker.register(dynamic)
    alias = worker.register(dynamic)
    assert active == {handle.digest}
    worker.unregister(handle)
    assert active == {alias.digest}
    worker.unregister(alias)
    assert not active and not prepared


def test_initial_mpi_direct_register_rollback_aborts_only_uncommitted_workers():
    class FailingCommitWorker:
        def __init__(self):
            self.aborted = []
            self.unregistered = []

        def remote_prepare_register(self, worker_id, *args):
            return _FakeRemoteControlResult(worker_id)

        def remote_commit_register(self, worker_id, *args):
            return _FakeRemoteControlResult(worker_id, ok=worker_id == 0, error_message="commit failed")

        def remote_abort_register(self, worker_id, *args):
            self.aborted.append(worker_id)
            return _FakeRemoteControlResult(worker_id)

        def remote_unregister(self, worker_id, *args):
            self.unregistered.append(worker_id)
            return _FakeRemoteControlResult(worker_id)

    worker = Worker(level=4, num_sub_workers=0)
    hub = worker_mod._MpiDirectTransportHub(MAX_FRAME_BYTES)
    topology = worker_mod.MpiDirectTopology.from_dict(
        {
            "executor_ranks": [
                {"rank": worker_id + 1, "worker_id": worker_id, "host": "localhost", "platform": "a2a3sim"}
                for worker_id in range(2)
            ]
        }
    )
    worker._configure_mpi_direct(topology, 1, hub)
    worker.register(RemoteCallable(_REMOTE_NOOP_ORCH_TARGET), workers=[0, 1])
    fake = FailingCommitWorker()
    worker._worker = fake  # type: ignore[assignment]

    with pytest.raises(RuntimeError, match="commit failed"):
        worker._publish_initial_mpi_direct_callables()

    assert fake.aborted == [1]
    assert fake.unregistered == [0]


def test_remote_unregister_exception_is_best_effort_and_marks_uncertain():
    class FailingUnregisterWorker:
        def remote_unregister(self, *args):
            raise RuntimeError("unregister transport failed")

    worker = Worker(level=4, num_sub_workers=0)
    (worker_id,) = _configure_direct_workers(worker)
    handle = worker.register(RemoteCallable(_REMOTE_NOOP_ORCH_TARGET), workers=[worker_id])
    worker._lifecycle = worker_mod._Lifecycle.READY
    worker._worker = FailingUnregisterWorker()  # type: ignore[assignment]

    worker.unregister(handle)

    assert handle.digest in worker._uncertain_hashids
    assert handle.digest not in worker._identity_registry
    with pytest.raises(RuntimeError, match="REGISTER_CLEANUP_UNCERTAIN"):
        worker.register(RemoteCallable(_REMOTE_NOOP_ORCH_TARGET), workers=[worker_id])


def test_callable_handle_public_constructor_returns_unbound_handle():
    handle = CallableHandle(
        "sha256:" + "0" * 64,
        cast(CallableKindName, "PYTHON_SERIALIZED"),
        cast(TargetNamespaceName, "LOCAL_PYTHON"),
    )

    assert handle.digest == bytes(32)
    assert handle._handle_id == -1
    assert handle._owner_id is None
    assert not hasattr(handle, "slot_id")
    assert not hasattr(handle, "cid")


def test_forged_public_handle_is_rejected_by_worker_apis():
    worker = Worker(level=3, num_sub_workers=0)
    real = worker.register(_py_target)
    forged = CallableHandle(
        real.hashid,
        cast(CallableKindName, real.kind),
        cast(TargetNamespaceName, real.target_namespace),
    )
    try:
        with pytest.raises(KeyError, match="does not belong|not live"):
            worker.unregister(forged)
        with pytest.raises(KeyError, match="does not belong|not live"):
            worker._resolve_handle(forged)
    finally:
        worker.close()


def test_mutated_handle_fields_are_rejected():
    worker = Worker(level=3, num_sub_workers=0)
    handle = worker.register(_py_target)
    try:
        handle.kind = "CHIP_CALLABLE"
        with pytest.raises(RuntimeError, match="CALLABLE_HANDLE_MUTATED"):
            worker._resolve_handle(handle)
    finally:
        worker.close()


def test_uncertain_cleanup_hashid_blocks_live_handle_resolution():
    worker = Worker(level=3, num_sub_workers=0)
    handle = worker.register(_py_target)
    try:
        worker._uncertain_hashids.add(handle.digest)
        with pytest.raises(RuntimeError, match="REGISTER_CLEANUP_UNCERTAIN"):
            worker._resolve_handle(handle)
    finally:
        worker.close()
