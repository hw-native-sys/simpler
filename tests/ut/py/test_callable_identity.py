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
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace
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
    RemoteWorkerSpec,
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


def _remote_raises_orch(orch, args, cfg):
    raise RuntimeError("remote boom")


def _remote_sleep_orch(orch, args, cfg):
    time.sleep(1.0)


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


def _remote_fail_before_write_orch(orch, args, cfg):
    raise RuntimeError("remote producer failed before write")


def _remote_mark_u8_orch(orch, args, cfg):
    data = _remote_u8_view(args.tensor(0))
    for i in range(len(data)):
        data[i] = 99


def _remote_exit_orch(orch, args, cfg):
    os._exit(70)


def _remote_sum_u8_orch(orch, args, cfg):
    src_data = _remote_u8_view(args.tensor(0))
    dst_data = _remote_u8_view(args.tensor(1))
    dst_data[0] = sum(int(b) for b in src_data) & 0xFF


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


def _remote_submit_inner_sub_orch(orch, args, cfg):
    from simpler.remote_l3_session import get_inner_handle  # noqa: PLC0415

    sub_args = TaskArgs()
    sub_args.add_scalar(17)
    orch.submit_sub(get_inner_handle(_INNER_SUB_HASHID), sub_args)


def _remote_inner_sub_increments_u8(args):
    view = args[0].buffer
    for i in range(int(args[0].shapes[0])):
        view[i] = (int(view[i]) + 1) & 0xFF


_INNER_SUB_INCREMENT_HASHID = compute_callable_hashid(
    build_python_import_descriptor("tests.ut.py.test_callable_identity", "_remote_inner_sub_increments_u8")
)


def _remote_forward_args_to_sub_orch(orch, args, cfg):
    """Forward the args this runner received, unmodified, to a forked child of its inner Worker."""
    from simpler.remote_l3_session import get_inner_handle  # noqa: PLC0415

    sub_args = TaskArgs()
    for i in range(args.tensor_count()):
        sub_args.add_tensor(args.tensor(i), TensorArgType.INOUT)
    orch.submit_sub(get_inner_handle(_INNER_SUB_INCREMENT_HASHID), sub_args)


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


def _free_tcp_port() -> int:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    except PermissionError as exc:
        pytest.skip(f"local TCP sockets are not permitted in this sandbox: {exc}")
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


class _RemoteL3Daemon:
    """A `simpler.remote_l3_worker` subprocess that is waited for, not slept on.

    `await_ready()` polls the port until it accepts a connection. The interval
    between spawning the daemon and its `listen()` is interpreter start, import
    and bind — a duration that holds on an idle machine and is refused on a
    loaded one, so it cannot be guessed at (#1508). A worker-side timeout does
    not cover this: a closed port refuses immediately rather than timing out.

    The daemon's output goes to a temporary file, not `DEVNULL`, so a daemon
    that dies during startup reports why instead of surfacing as a bare
    `ConnectionRefusedError`. A file rather than a pipe because the daemon
    outlives startup and nothing drains a pipe, which would eventually block it.

    A probe connection is safe: `_serve_loop` accepts serially, and the
    immediate close makes `_read_json` raise `EOFError`, which
    `_serve_connection` absorbs before accepting the next caller.
    """

    READY_TIMEOUT_S = 30.0
    STOP_TIMEOUT_S = 5.0

    def __init__(self, port: int) -> None:
        self.port = port
        self._log = tempfile.NamedTemporaryFile("w+", suffix=".log")  # noqa: SIM115
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "simpler.remote_l3_worker", "--host", "127.0.0.1", "--port", str(port)],
            stdout=self._log,
            stderr=subprocess.STDOUT,
        )

    def _output(self) -> str:
        self._log.seek(0)
        return self._log.read().strip() or "(daemon produced no output)"

    def await_ready(self, timeout_s: float = READY_TIMEOUT_S) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise AssertionError(
                    f"remote-L3 daemon exited with {self._proc.returncode} before listening on "
                    f"port {self.port}\ndaemon output:\n{self._output()}"
                )
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.5):
                    return
            except OSError:
                time.sleep(0.01)
        raise AssertionError(
            f"remote-L3 daemon did not accept a connection on port {self.port} within "
            f"{timeout_s:.0f}s\ndaemon output:\n{self._output()}"
        )

    def stop(self) -> None:
        try:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=self.STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=self.STOP_TIMEOUT_S)
        finally:
            self._log.close()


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
        with pytest.raises(RuntimeError, match="add at least one remote worker"):
            worker.register(RemoteCallable("pkg.remote:orch"), workers=[0])

        worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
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


def test_remote_worker_id_stays_stable_when_local_worker_is_added_later(monkeypatch):
    class FakeCWorker:
        def __init__(self, *args):
            self.remote_worker_ids = []
            self.closed = False
            self.pipeline_depth = None

        def add_remote_l3_socket(self, worker_id, *args):
            self.remote_worker_ids.append(worker_id)

        # Eager init() forks the local L3 child and starts the C++ scheduler, so
        # the mock must satisfy the register/init/orchestrator surface.
        def _map_mailbox(self, fd, extent):
            shm = next(shm for shm in worker._next_level_shms if shm._fd == fd)
            assert worker_mod._mailbox_extent(shm) == extent
            return worker_mod._mailbox_addr(shm)

        def add_sub_worker(self, *args):
            pass

        def add_next_level_worker(self, *args):
            pass

        def add_next_level_worker_at(self, *args):
            pass

        def configure_pipeline_depth(self, depth):
            self.pipeline_depth = depth

        def init(self):
            pass

        def get_orchestrator(self):
            return SimpleNamespace(_cancel_wait_any=lambda: None)

        def check_control_payloads_retired(self):
            pass

        def close(self):
            self.closed = True

    fake_c_worker = FakeCWorker()
    opened_worker_ids = []

    def fake_worker_ctor(*args):
        return fake_c_worker

    def fake_open_remote_session(self, *, spec, worker_id, session_id, deadline):
        opened_worker_ids.append(worker_id)
        return worker_mod._RemoteSession(  # noqa: SLF001
            worker_id=worker_id,
            session_id=session_id,
            command_host="127.0.0.1",
            command_port=1,
            health_host="127.0.0.1",
            health_port=2,
            pid=0,
        )

    monkeypatch.setattr(worker_mod, "_Worker", fake_worker_ctor)
    monkeypatch.setattr(Worker, "_open_remote_session", fake_open_remote_session)

    worker = Worker(level=4, num_sub_workers=0)
    try:
        remote_worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
        local_worker_id = worker.add_worker(Worker(level=3, num_sub_workers=0))

        assert remote_worker_id == 0
        assert local_worker_id == 1

        handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=[remote_worker_id])
        assert worker._resolve_handle(handle).eligible_worker_ids == (remote_worker_id,)

        worker.init()
        assert fake_c_worker.pipeline_depth == 2

        assert opened_worker_ids == [remote_worker_id]
        assert fake_c_worker.remote_worker_ids == [remote_worker_id]
    finally:
        worker.close()


def test_remote_session_manifest_uses_endpoint_host_as_default_bind():
    worker = Worker(level=4, num_sub_workers=0)
    try:
        loopback = worker._build_remote_manifest(
            spec=RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"),
            worker_id=0,
            session_id=1,
            startup_remaining_s=30.0,
        )
        assert loopback["listen_host"] == "127.0.0.1"
        assert loopback["connect_host"] == "127.0.0.1"

        remote = worker._build_remote_manifest(
            spec=RemoteWorkerSpec(endpoint="10.0.0.8:19073", platform="a2a3sim"),
            worker_id=0,
            session_id=1,
            startup_remaining_s=30.0,
        )
        assert remote["listen_host"] == "10.0.0.8"
        assert remote["connect_host"] == "10.0.0.8"
    finally:
        worker.close()


def test_remote_manifest_carries_pre_registered_inner_chip_callable():
    worker = Worker(level=4, num_sub_workers=0)
    chip = ChipCallable.build(signature=[], func_name="x", binary=b"\x01", children=[])
    try:
        worker_id = worker.add_remote_worker(
            RemoteWorkerSpec(
                endpoint="127.0.0.1:19073",
                platform="a2a3sim",
                device_ids=(0,),
            )
        )
        handle = worker.register(chip)
        manifest = worker._build_remote_manifest(
            spec=worker._remote_worker_specs[0],
            worker_id=worker_id,
            session_id=1,
            startup_remaining_s=30.0,
        )

        assert len(manifest["inner_l3_worker"]) == 1
        entry = manifest["inner_l3_worker"][0]
        assert entry["hashid"] == handle.digest.hex()
        command = encode_register_callable_command(
            RemoteRegistryTarget.INNER_L3_WORKER,
            CallableKind.CHIP_CALLABLE,
            handle.digest,
            1,
            bytes.fromhex(entry["payload_hex"]),
        )
        digest, kind, registry, target = _prepare_register_callable(command, manifest)
        assert digest == handle.digest
        assert kind is CallableKind.CHIP_CALLABLE
        assert registry is RemoteRegistryTarget.INNER_L3_WORKER
        assert isinstance(target, ChipCallable)
    finally:
        worker.close()


def test_remote_session_manifest_requires_wildcard_bind_opt_in():
    worker = Worker(level=4, num_sub_workers=0)
    try:
        spec = RemoteWorkerSpec(
            endpoint="10.0.0.8:19073",
            platform="a2a3sim",
            session_listen_host="0.0.0.0",
        )
        with pytest.raises(ValueError, match="wildcard session bind"):
            worker._build_remote_manifest(spec=spec, worker_id=0, session_id=1, startup_remaining_s=30.0)

        opted_in = worker._build_remote_manifest(
            spec=RemoteWorkerSpec(
                endpoint="10.0.0.8:19073",
                platform="a2a3sim",
                session_listen_host="0.0.0.0",
                allow_wildcard_session_bind=True,
            ),
            worker_id=0,
            session_id=1,
            startup_remaining_s=30.0,
        )
        assert opted_in["listen_host"] == "0.0.0.0"
        assert opted_in["connect_host"] == "10.0.0.8"
    finally:
        worker.close()


def test_remote_submit_target_uses_stable_worker_id_after_mixed_add_order():
    class FakeCOrchestrator:
        def submit_next_level(self, *args):
            self.submit_next_level_args = args

    worker = Worker(level=4, num_sub_workers=0)
    try:
        remote_worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
        local_worker_id = worker.add_worker(Worker(level=3, num_sub_workers=0))
        assert (remote_worker_id, local_worker_id) == (0, 1)

        handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=[remote_worker_id])
        fake = FakeCOrchestrator()
        orch = Orchestrator(fake, worker=worker)  # type: ignore[arg-type]

        orch.submit_next_level(handle, TaskArgs(), worker=remote_worker_id)

        call = fake.submit_next_level_args
        assert call[5] == remote_worker_id
        assert call[6] == [remote_worker_id]
    finally:
        worker.close()


def test_local_submit_target_maps_stable_worker_id_after_mixed_add_order():
    class FakeCOrchestrator:
        def submit_next_level(self, *args):
            self.submit_next_level_args = args

    worker = Worker(level=4, num_sub_workers=0)
    try:
        remote_worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
        local_worker_id = worker.add_worker(Worker(level=3, num_sub_workers=0))
        assert (remote_worker_id, local_worker_id) == (0, 1)

        handle = worker.register(_py_target)
        fake = FakeCOrchestrator()
        orch = Orchestrator(fake, worker=worker)  # type: ignore[arg-type]

        orch.submit_next_level(handle, TaskArgs(), worker=local_worker_id)

        call = fake.submit_next_level_args
        assert call[5] == local_worker_id
        assert call[6] == []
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


def test_remote_callable_submit_passes_remote_sidecar_to_cpp_facade():
    class FakeCOrchestrator:
        def submit_next_level(self, *args):
            self.submit_next_level_args = args

        def submit_next_level_group(self, *args):
            self.submit_next_level_group_args = args

    worker = Worker(level=4, num_sub_workers=0)
    try:
        worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
        handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=[worker_id])
        fake = FakeCOrchestrator()
        orch = Orchestrator(fake, worker=worker)  # type: ignore[arg-type]

        buf = RemoteBufferHandle._from_remote_allocation(
            worker_id=worker_id,
            buffer_id=1,
            generation=1,
            address_space=RemoteAddressSpace.REMOTE_DEVICE,
            nbytes=16,
        )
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
    remote_buf = RemoteBufferHandle._from_remote_allocation(
        worker_id=0,
        buffer_id=1,
        generation=1,
        address_space=RemoteAddressSpace.REMOTE_DEVICE,
        nbytes=4,
    )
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
        worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
        handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=[worker_id])
        fake = FakeCOrchestrator()
        orch = Orchestrator(fake, worker=worker)  # type: ignore[arg-type]
        remote_buf = RemoteBufferHandle._from_remote_allocation(
            worker_id=worker_id,
            buffer_id=1,
            generation=1,
            address_space=RemoteAddressSpace.REMOTE_DEVICE,
            nbytes=4,
        )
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
        worker_ids = [
            worker.add_remote_worker(RemoteWorkerSpec(endpoint=f"127.0.0.1:{19073 + i}", platform="a2a3sim"))
            for i in range(2)
        ]
        handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=worker_ids)
        fake = FakeCOrchestrator()
        orch = Orchestrator(fake, worker=worker)  # type: ignore[arg-type]
        remote_bufs = [
            RemoteBufferHandle._from_remote_allocation(
                worker_id=worker_id,
                buffer_id=i + 1,
                generation=1,
                address_space=RemoteAddressSpace.REMOTE_DEVICE,
                nbytes=4,
            )
            for i, worker_id in enumerate(worker_ids)
        ]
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
        worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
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
        worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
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
        worker_id0 = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
        worker_id1 = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19074", platform="a2a3sim"))
        handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=[worker_id0, worker_id1])
        fake = FakeCOrchestrator()
        orch = Orchestrator(fake, worker=worker)  # type: ignore[arg-type]

        buf = RemoteBufferHandle._from_remote_allocation(
            worker_id=worker_id1,
            buffer_id=1,
            generation=1,
            address_space=RemoteAddressSpace.REMOTE_DEVICE,
            nbytes=16,
        )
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
        worker_id0 = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
        worker_id1 = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19074", platform="a2a3sim"))
        handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=[worker_id0])
        fake = FakeCOrchestrator()
        orch = Orchestrator(fake, worker=worker)  # type: ignore[arg-type]

        buf = RemoteBufferHandle._from_remote_allocation(
            worker_id=worker_id1,
            buffer_id=1,
            generation=1,
            address_space=RemoteAddressSpace.REMOTE_DEVICE,
            nbytes=16,
        )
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
        worker_id0 = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
        worker_id1 = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19074", platform="a2a3sim"))
        handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=[worker_id0, worker_id1])
        fake = FakeCOrchestrator()
        orch = Orchestrator(fake, worker=worker)  # type: ignore[arg-type]

        buf0 = RemoteBufferHandle._from_remote_allocation(
            worker_id=worker_id0,
            buffer_id=1,
            generation=1,
            address_space=RemoteAddressSpace.REMOTE_DEVICE,
            nbytes=16,
        )
        buf1 = RemoteBufferHandle._from_remote_allocation(
            worker_id=worker_id1,
            buffer_id=2,
            generation=1,
            address_space=RemoteAddressSpace.REMOTE_DEVICE,
            nbytes=16,
        )
        args0 = TaskArgs()
        args0.add_tensor(RemoteTensorRef(buf0, shape=(4,), dtype=DataType.UINT8), TensorArgType.INPUT)
        args1 = TaskArgs()
        args1.add_tensor(RemoteTensorRef(buf1, shape=(4,), dtype=DataType.UINT8), TensorArgType.INPUT)
        orch.submit_next_level_group(handle, [args0, args1], workers=[worker_id0, worker_id1])

        assert fake.submit_next_level_group_args[6] == [[worker_id0], [worker_id1]]
    finally:
        worker.close()


def test_remote_worker_requires_reachable_daemon_before_registration():
    worker = Worker(level=4, num_sub_workers=0)
    try:
        worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:1", platform="a2a3sim"))
        worker.register(RemoteCallable("pkg.remote:orch"), workers=[worker_id])
        with pytest.raises((ConnectionRefusedError, OSError, RuntimeError)):
            worker.init()
    finally:
        worker.close()


def test_remote_sim_noop_task_roundtrip():
    port = _free_tcp_port()
    daemon = _RemoteL3Daemon(port)
    worker = Worker(level=4, num_sub_workers=0, remote_session_timeout_s=10)
    try:
        daemon.await_ready()
        worker_id = worker.add_remote_worker(
            RemoteWorkerSpec(endpoint=f"127.0.0.1:{port}", platform="a2a3sim", transport="host_tcp")
        )
        handle = worker.register(
            RemoteCallable("tests.ut.py.test_callable_identity:_remote_noop_orch"),
            workers=[worker_id],
        )
        worker.init()

        def parent_orch(orch, _args, cfg):
            orch.submit_next_level(handle, TaskArgs(), cfg, worker=worker_id)

        worker.run(parent_orch)
    finally:
        worker.close()
        daemon.stop()


def test_remote_sim_prepare_callable_control_roundtrip():
    port = _free_tcp_port()
    daemon = _RemoteL3Daemon(port)
    worker = Worker(level=4, num_sub_workers=0, remote_session_timeout_s=10)
    try:
        daemon.await_ready()
        worker_id = worker.add_remote_worker(
            RemoteWorkerSpec(endpoint=f"127.0.0.1:{port}", platform="a2a3sim", transport="host_tcp")
        )
        handle = worker.register(
            RemoteCallable("tests.ut.py.test_callable_identity:_remote_noop_orch"),
            workers=[worker_id],
        )
        worker.init()
        assert worker._worker is not None
        worker._worker.control_prepare(worker_id, handle.digest)

        def parent_orch(orch, _args, cfg):
            orch.submit_next_level(handle, TaskArgs(), cfg, worker=worker_id)

        worker.run(parent_orch)
    finally:
        worker.close()
        daemon.stop()


def test_remote_sim_error_completion_raises_root_error():
    port = _free_tcp_port()
    daemon = _RemoteL3Daemon(port)
    worker = Worker(level=4, num_sub_workers=0, remote_session_timeout_s=10)
    try:
        daemon.await_ready()
        worker_id = worker.add_remote_worker(
            RemoteWorkerSpec(endpoint=f"127.0.0.1:{port}", platform="a2a3sim", transport="host_tcp")
        )
        handle = worker.register(
            RemoteCallable("tests.ut.py.test_callable_identity:_remote_raises_orch"),
            workers=[worker_id],
        )
        worker.init()

        def parent_orch(orch, _args, cfg):
            orch.submit_next_level(handle, TaskArgs(), cfg, worker=worker_id)

        with pytest.raises(RuntimeError, match="remote boom"):
            worker.run(parent_orch)
    finally:
        worker.close()
        daemon.stop()


def test_remote_sim_post_init_register_roundtrip():
    port = _free_tcp_port()
    daemon = _RemoteL3Daemon(port)
    worker = Worker(level=4, num_sub_workers=0, remote_session_timeout_s=10)
    try:
        daemon.await_ready()
        worker_id = worker.add_remote_worker(
            RemoteWorkerSpec(endpoint=f"127.0.0.1:{port}", platform="a2a3sim", transport="host_tcp")
        )
        worker.init()
        handle = worker.register(
            RemoteCallable("tests.ut.py.test_callable_identity:_remote_noop_orch"),
            workers=[worker_id],
        )

        def parent_orch(orch, _args, cfg):
            orch.submit_next_level(handle, TaskArgs(), cfg, worker=worker_id)

        worker.run(parent_orch)
    finally:
        worker.close()
        daemon.stop()


def test_remote_sim_unregister_then_reregister_roundtrip():
    port = _free_tcp_port()
    daemon = _RemoteL3Daemon(port)
    worker = Worker(level=4, num_sub_workers=0, remote_session_timeout_s=10)
    try:
        daemon.await_ready()
        worker_id = worker.add_remote_worker(
            RemoteWorkerSpec(endpoint=f"127.0.0.1:{port}", platform="a2a3sim", transport="host_tcp")
        )
        worker.init()

        def run_handle(handle):
            def parent_orch(orch, _args, cfg):
                orch.submit_next_level(handle, TaskArgs(), cfg, worker=worker_id)

            worker.run(parent_orch)

        first = worker.register(
            RemoteCallable("tests.ut.py.test_callable_identity:_remote_noop_orch"),
            workers=[worker_id],
        )
        run_handle(first)
        worker.unregister(first)

        second = worker.register(
            RemoteCallable("tests.ut.py.test_callable_identity:_remote_noop_orch"),
            workers=[worker_id],
        )
        run_handle(second)
    finally:
        worker.close()
        daemon.stop()


def test_remote_sim_health_lane_stays_live_during_long_task():
    port = _free_tcp_port()
    daemon = _RemoteL3Daemon(port)
    worker = Worker(level=4, num_sub_workers=0, remote_session_timeout_s=5)
    try:
        daemon.await_ready()
        worker_id = worker.add_remote_worker(
            RemoteWorkerSpec(endpoint=f"127.0.0.1:{port}", platform="a2a3sim", transport="host_tcp")
        )
        handle = worker.register(
            RemoteCallable("tests.ut.py.test_callable_identity:_remote_sleep_orch"),
            workers=[worker_id],
        )
        worker.init()

        def parent_orch(orch, _args, cfg):
            orch.submit_next_level(handle, TaskArgs(), cfg, worker=worker_id)

        worker.run(parent_orch)
    finally:
        worker.close()
        daemon.stop()


def test_remote_sim_inner_python_import_register_runs_sub_task():
    port = _free_tcp_port()
    daemon = _RemoteL3Daemon(port)
    worker = Worker(level=4, num_sub_workers=0, remote_session_timeout_s=10)
    inner_committed = False
    worker_id = -1
    try:
        daemon.await_ready()
        worker_id = worker.add_remote_worker(
            RemoteWorkerSpec(
                endpoint=f"127.0.0.1:{port}",
                platform="a2a3sim",
                transport="host_tcp",
                num_sub_workers=1,
            )
        )
        handle = worker.register(
            RemoteCallable("tests.ut.py.test_callable_identity:_remote_submit_inner_sub_orch"),
            workers=[worker_id],
        )
        worker.init()
        assert worker._worker is not None
        inner_digest = hashid_to_digest(_INNER_SUB_HASHID)
        target = b"tests.ut.py.test_callable_identity:_remote_inner_sub_noop"
        result = worker._worker.remote_prepare_register(
            worker_id,
            "INNER_L3_WORKER",
            "PYTHON_IMPORT",
            target,
            inner_digest,
        )
        assert result.ok, result.error_message
        result = worker._worker.remote_commit_register(
            worker_id,
            "INNER_L3_WORKER",
            "PYTHON_IMPORT",
            inner_digest,
        )
        assert result.ok, result.error_message
        inner_committed = True

        def parent_orch(orch, _args, cfg):
            orch.submit_next_level(handle, TaskArgs(), cfg, worker=worker_id)

        worker.run(parent_orch)

        result = worker._worker.remote_unregister(
            worker_id,
            "INNER_L3_WORKER",
            "PYTHON_IMPORT",
            inner_digest,
        )
        assert result.ok, result.error_message
        inner_committed = False
    finally:
        if inner_committed and worker._worker is not None:
            try:
                worker._worker.remote_unregister(
                    worker_id,
                    "INNER_L3_WORKER",
                    "PYTHON_IMPORT",
                    hashid_to_digest(_INNER_SUB_HASHID),
                )
            except Exception:
                pass
        worker.close()
        daemon.stop()


def test_remote_sim_buffer_copy_roundtrip():
    port = _free_tcp_port()
    daemon = _RemoteL3Daemon(port)
    worker = Worker(level=4, num_sub_workers=0, remote_session_timeout_s=10)
    try:
        daemon.await_ready()
        worker_id = worker.add_remote_worker(
            RemoteWorkerSpec(endpoint=f"127.0.0.1:{port}", platform="a2a3sim", transport="host_tcp")
        )
        handle = worker.register(
            RemoteCallable("tests.ut.py.test_callable_identity:_remote_increment_u8_orch"),
            workers=[worker_id],
        )
        worker.init()

        remote_buf = worker.remote_malloc(worker=worker_id, nbytes=4)
        src = (ctypes.c_ubyte * 4)(1, 2, 3, 4)
        worker.remote_copy_to(remote_buf, src, 4)

        def parent_orch(orch, _args, cfg):
            task_args = TaskArgs()
            task_args.add_tensor(
                RemoteTensorRef(remote_buf, shape=(4,), dtype=DataType.UINT8),
                TensorArgType.INOUT,
            )
            orch.submit_next_level(handle, task_args, cfg, worker=worker_id)

        worker.run(parent_orch)

        dst = (ctypes.c_ubyte * 4)()
        worker.remote_copy_from(remote_buf, dst, 4)
        assert bytes(dst) == b"\x02\x03\x04\x05"
        worker.remote_free(remote_buf)
    finally:
        worker.close()
        daemon.stop()


def test_remote_sim_task_args_forward_to_an_inner_forked_child():
    # A remote orchestration function receives the same wire TaskArgs every other level does, so it
    # forwards its own args to a child of its inner Worker with no conversion. The child resolves
    # each embedded descriptor through its own import registry — the resolution a chip child makes
    # for a next-level submit — and its write lands in the backing the parent reads back.
    port = _free_tcp_port()
    daemon = _RemoteL3Daemon(port)
    worker = Worker(level=4, num_sub_workers=0, remote_session_timeout_s=10)
    inner_digest = hashid_to_digest(_INNER_SUB_INCREMENT_HASHID)
    inner_committed = False
    try:
        daemon.await_ready()
        worker_id = worker.add_remote_worker(
            RemoteWorkerSpec(
                endpoint=f"127.0.0.1:{port}",
                platform="a2a3sim",
                transport="host_tcp",
                num_sub_workers=1,
            )
        )
        handle = worker.register(
            RemoteCallable("tests.ut.py.test_callable_identity:_remote_forward_args_to_sub_orch"),
            workers=[worker_id],
        )
        worker.init()
        assert worker._worker is not None
        target = b"tests.ut.py.test_callable_identity:_remote_inner_sub_increments_u8"
        result = worker._worker.remote_prepare_register(
            worker_id, "INNER_L3_WORKER", "PYTHON_IMPORT", target, inner_digest
        )
        assert result.ok, result.error_message
        result = worker._worker.remote_commit_register(worker_id, "INNER_L3_WORKER", "PYTHON_IMPORT", inner_digest)
        assert result.ok, result.error_message
        inner_committed = True

        remote_buf = worker.remote_malloc(worker=worker_id, nbytes=4)
        worker.remote_copy_to(remote_buf, (ctypes.c_ubyte * 4)(1, 2, 3, 4), 4)

        def parent_orch(orch, _args, cfg):
            task_args = TaskArgs()
            task_args.add_tensor(
                RemoteTensorRef(remote_buf, shape=(4,), dtype=DataType.UINT8),
                TensorArgType.INOUT,
            )
            orch.submit_next_level(handle, task_args, cfg, worker=worker_id)

        worker.run(parent_orch)

        dst = (ctypes.c_ubyte * 4)()
        worker.remote_copy_from(remote_buf, dst, 4)
        assert bytes(dst) == b"\x02\x03\x04\x05"
        worker.remote_free(remote_buf)
    finally:
        if inner_committed and worker._worker is not None:
            try:
                worker._worker.remote_unregister(worker_id, "INNER_L3_WORKER", "PYTHON_IMPORT", inner_digest)
            except Exception:
                pass
        worker.close()
        daemon.stop()


def test_remote_sim_imported_buffer_runs_on_peer_worker():
    owner_port = _free_tcp_port()
    peer_port = _free_tcp_port()
    owner_daemon = _RemoteL3Daemon(owner_port)
    peer_daemon = _RemoteL3Daemon(peer_port)
    worker = Worker(level=4, num_sub_workers=0, remote_session_timeout_s=10)
    try:
        owner_daemon.await_ready()
        peer_daemon.await_ready()
        owner_worker_id = worker.add_remote_worker(
            RemoteWorkerSpec(
                endpoint=f"127.0.0.1:{owner_port}",
                platform="a2a3sim",
                transport="host_tcp",
                device_ids=(0,),
            )
        )
        peer_worker_id = worker.add_remote_worker(
            RemoteWorkerSpec(endpoint=f"127.0.0.1:{peer_port}", platform="a2a3sim", transport="host_tcp")
        )
        handle = worker.register(
            RemoteCallable("tests.ut.py.test_callable_identity:_remote_increment_u8_orch"),
            workers=[peer_worker_id],
        )
        worker.init()

        owner_buf = worker.remote_malloc(worker=owner_worker_id, nbytes=4)
        src = (ctypes.c_ubyte * 4)(10, 11, 12, 13)
        worker.remote_copy_to(owner_buf, src, 4)
        exported = worker.remote_export(owner_buf, access="readwrite")
        peer_buf = worker.remote_import(exported, worker=peer_worker_id)

        def parent_orch(orch, _args, cfg):
            task_args = TaskArgs()
            task_args.add_tensor(
                RemoteTensorRef(peer_buf, shape=(4,), dtype=DataType.UINT8),
                TensorArgType.INOUT,
            )
            orch.submit_next_level(handle, task_args, cfg, worker=peer_worker_id)

        worker.run(parent_orch)

        worker.remote_release_import(peer_buf)
        dst = (ctypes.c_ubyte * 4)()
        worker.remote_copy_from(owner_buf, dst, 4)
        assert bytes(dst) == b"\x0b\x0c\x0d\x0e"
        worker.remote_free(owner_buf)
    finally:
        worker.close()
        for daemon in (owner_daemon, peer_daemon):
            daemon.stop()


def _make_remote_import_test_values(worker):
    owner = RemoteBufferHandle._from_remote_allocation(
        worker_id=0,
        buffer_id=1,
        generation=1,
        address_space=RemoteAddressSpace.REMOTE_DEVICE,
        nbytes=4,
    )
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


def _make_remote_import_test_handle(owner):
    owner._acquire_import_ref()
    return RemoteBufferHandle._from_imported_mapping(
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


def _start_fake_remote_worker(worker, fake):
    worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
    worker._worker = fake
    worker._lifecycle = worker_mod._Lifecycle.READY
    return worker_id


def test_remote_owner_free_waits_for_import_release():
    worker = Worker(level=4, num_sub_workers=0)
    owner = RemoteBufferHandle._from_remote_allocation(
        worker_id=0,
        buffer_id=1,
        generation=1,
        address_space=RemoteAddressSpace.REMOTE_DEVICE,
        nbytes=4,
    )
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
    worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
    importer_worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19074", platform="a2a3sim"))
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
    owner = RemoteBufferHandle._from_remote_allocation(
        worker_id=0,
        buffer_id=1,
        generation=1,
        address_space=RemoteAddressSpace.REMOTE_DEVICE,
        nbytes=4,
    )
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

    class FailingRemoteWorker:
        def __init__(self):
            self.owner_ref_seen = None

        def remote_import(self, *args):
            self.owner_ref_seen = owner._live_import_refs
            raise RuntimeError("import failed")

    fake = FailingRemoteWorker()
    worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
    worker._worker = fake  # type: ignore[assignment]
    worker._lifecycle = worker_mod._Lifecycle.READY

    with pytest.raises(RuntimeError, match="import failed"):
        worker.remote_import(exported, worker=worker_id)

    assert fake.owner_ref_seen == 1
    assert owner._live_import_refs == 1
    assert worker._ordered_cleanup_error is not None


def test_remote_import_interrupt_after_owner_pin_retires_the_pin(monkeypatch):
    worker = Worker(level=4, num_sub_workers=0)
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
    owner = RemoteBufferHandle._from_remote_allocation(
        worker_id=0,
        buffer_id=1,
        generation=1,
        address_space=RemoteAddressSpace.REMOTE_DEVICE,
        nbytes=4,
    )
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
    worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
    worker._worker = fake  # type: ignore[assignment]
    worker._lifecycle = worker_mod._Lifecycle.READY
    monkeypatch.setattr(RemoteBufferHandle, "_from_imported_mapping", staticmethod(fail_from_imported_mapping))

    with pytest.raises(RuntimeError, match="handle build failed"):
        worker.remote_import(exported, worker=worker_id)

    assert fake.released == (0, 0, 1, 1, 7)
    assert owner._live_import_refs == 0


def test_remote_import_rolls_back_a_mapping_published_before_caller_interruption(monkeypatch):
    worker = Worker(level=4, num_sub_workers=0)
    owner = RemoteBufferHandle._from_remote_allocation(
        worker_id=0,
        buffer_id=1,
        generation=1,
        address_space=RemoteAddressSpace.REMOTE_DEVICE,
        nbytes=4,
    )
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
    worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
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
    owner = RemoteBufferHandle._from_remote_allocation(
        worker_id=0,
        buffer_id=1,
        generation=1,
        address_space=RemoteAddressSpace.REMOTE_DEVICE,
        nbytes=4,
    )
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

    class FakeRemoteWorker:
        def __init__(self):
            self.release_calls = 0

        def remote_release_import(self, *args):
            self.release_calls += 1

    fake = FakeRemoteWorker()
    worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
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
    owner, _exported = _make_remote_import_test_values(worker)
    imported = _make_remote_import_test_handle(owner)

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
    owner, _exported = _make_remote_import_test_values(worker)
    imported = _make_remote_import_test_handle(owner)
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
    owner, _exported = _make_remote_import_test_values(worker)
    imported = _make_remote_import_test_handle(owner)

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
    owner = RemoteBufferHandle._from_remote_allocation(
        worker_id=0,
        buffer_id=1,
        generation=1,
        address_space=RemoteAddressSpace.REMOTE_DEVICE,
        nbytes=4,
    )
    worker = Worker(level=4, num_sub_workers=0)
    worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))

    def make_export(*, worker_owner_id=None):
        return RemoteBufferExport._from_remote_export(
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
            worker_owner_id=worker_owner_id,
        )

    with pytest.raises(ValueError, match="forged"):
        worker.remote_import(make_export(), worker=worker_id)
    with pytest.raises(ValueError, match="different Worker"):
        worker.remote_import(make_export(worker_owner_id="other-worker"), worker=worker_id)

    exported = make_export(worker_owner_id=worker._owner_id)
    owner._mark_released()
    with pytest.raises(ValueError, match="stale"):
        worker.remote_import(exported, worker=worker_id)


def test_remote_pending_free_is_retained_when_control_fails():
    class FailingRemoteWorker:
        def remote_free(self, *args):
            raise RuntimeError("free failed")

    worker = Worker(level=4, num_sub_workers=0)
    owner = RemoteBufferHandle._from_remote_allocation(
        worker_id=0,
        buffer_id=1,
        generation=1,
        address_space=RemoteAddressSpace.REMOTE_DEVICE,
        nbytes=4,
    )
    owner._mark_released()
    worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
    worker._worker = FailingRemoteWorker()  # type: ignore[assignment]
    worker._lifecycle = worker_mod._Lifecycle.READY
    worker._pending_remote_buffer_frees = [owner]

    # Retained for a retry, and reported: this runs inside a run's fence-owned
    # cleanup, where returning normally publishes the run as cleanly finished
    # over a remote allocation it still owns.
    with pytest.raises(RuntimeError, match="remain owed"):
        worker._flush_pending_remote_frees()

    assert worker._pending_remote_buffer_frees == [owner]


def test_partial_init_failure_cleans_open_remote_session(monkeypatch):
    class FakeCWorker:
        def __init__(self):
            self.closed = False
            self.added = []

        def add_remote_l3_socket(self, *args):
            self.added.append(args)

        def check_control_payloads_retired(self):
            pass

        def close(self):
            self.closed = True

    fake_c_worker = FakeCWorker()

    def fake_worker_ctor(*args):
        return fake_c_worker

    calls = 0

    def fake_open_remote_session(self, *, spec, worker_id, session_id, deadline):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("second session failed")
        return worker_mod._RemoteSession(  # noqa: SLF001
            worker_id=worker_id,
            session_id=session_id,
            command_host="127.0.0.1",
            command_port=1,
            health_host="127.0.0.1",
            health_port=2,
            pid=0,
        )

    monkeypatch.setattr(worker_mod, "_Worker", fake_worker_ctor)
    monkeypatch.setattr(Worker, "_open_remote_session", fake_open_remote_session)

    worker = Worker(level=4, num_sub_workers=0)
    worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
    worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19074", platform="a2a3sim"))

    with pytest.raises(RuntimeError, match="second session failed"):
        worker.init()

    assert fake_c_worker.closed
    assert worker._worker is None
    assert worker._remote_sessions == []
    assert not worker._initialized


def test_partial_init_failure_closes_unregistered_open_remote_session(monkeypatch):
    class FailingAddCWorker:
        def __init__(self):
            self.closed = False

        def add_remote_l3_socket(self, *args):
            raise RuntimeError("remote socket register failed")

        def check_control_payloads_retired(self):
            pass

        def close(self):
            self.closed = True

    fake_c_worker = FailingAddCWorker()
    opened_session = worker_mod._RemoteSession(  # noqa: SLF001
        worker_id=0,
        session_id=123,
        command_host="127.0.0.1",
        command_port=1,
        health_host="127.0.0.1",
        health_port=2,
        pid=0,
    )
    closed_sessions = []

    def fake_worker_ctor(*args):
        return fake_c_worker

    def fake_open_remote_session(self, *, spec, worker_id, session_id, deadline):
        return opened_session

    def fake_close_remote_session(self, session):
        closed_sessions.append(session)

    monkeypatch.setattr(worker_mod, "_Worker", fake_worker_ctor)
    monkeypatch.setattr(Worker, "_open_remote_session", fake_open_remote_session)
    monkeypatch.setattr(Worker, "_close_remote_session", fake_close_remote_session)

    worker = Worker(level=4, num_sub_workers=0)
    worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))

    with pytest.raises(RuntimeError, match="remote socket register failed"):
        worker.init()

    assert closed_sessions == [opened_session]
    assert fake_c_worker.closed
    assert worker._worker is None
    assert worker._remote_sessions == []
    assert not worker._initialized
    worker.close()
    worker.close()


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


def test_remote_sim_failed_dependency_skips_consumer():
    port = _free_tcp_port()
    daemon = _RemoteL3Daemon(port)
    worker = Worker(level=4, num_sub_workers=0, remote_session_timeout_s=10)
    try:
        daemon.await_ready()
        worker_id = worker.add_remote_worker(
            RemoteWorkerSpec(endpoint=f"127.0.0.1:{port}", platform="a2a3sim", transport="host_tcp")
        )
        fail_handle = worker.register(
            RemoteCallable("tests.ut.py.test_callable_identity:_remote_fail_before_write_orch"),
            workers=[worker_id],
        )
        mark_handle = worker.register(
            RemoteCallable("tests.ut.py.test_callable_identity:_remote_mark_u8_orch"),
            workers=[worker_id],
        )
        worker.init()

        remote_buf = worker.remote_malloc(worker=worker_id, nbytes=4)
        src = (ctypes.c_ubyte * 4)(1, 2, 3, 4)
        worker.remote_copy_to(remote_buf, src, 4)

        def parent_orch(orch, _args, cfg):
            producer_args = TaskArgs()
            producer_args.add_tensor(
                RemoteTensorRef(remote_buf, shape=(4,), dtype=DataType.UINT8),
                TensorArgType.OUTPUT,
            )
            consumer_args = TaskArgs()
            consumer_args.add_tensor(
                RemoteTensorRef(remote_buf, shape=(4,), dtype=DataType.UINT8),
                TensorArgType.INPUT,
            )
            orch.submit_next_level(fail_handle, producer_args, cfg, worker=worker_id)
            orch.submit_next_level(mark_handle, consumer_args, cfg, worker=worker_id)

        with pytest.raises(RuntimeError, match="remote producer failed before write"):
            worker.run(parent_orch)

        dst = (ctypes.c_ubyte * 4)()
        worker.remote_copy_from(remote_buf, dst, 4)
        assert bytes(dst) == b"\x01\x02\x03\x04"
        worker.remote_free(remote_buf)
    finally:
        worker.close()
        daemon.stop()


def test_remote_sim_session_exit_becomes_endpoint_failure():
    port = _free_tcp_port()
    daemon = _RemoteL3Daemon(port)
    worker = Worker(level=4, num_sub_workers=0, remote_session_timeout_s=3)
    try:
        daemon.await_ready()
        worker_id = worker.add_remote_worker(
            RemoteWorkerSpec(endpoint=f"127.0.0.1:{port}", platform="a2a3sim", transport="host_tcp")
        )
        handle = worker.register(
            RemoteCallable("tests.ut.py.test_callable_identity:_remote_exit_orch"),
            workers=[worker_id],
        )
        worker.init()

        def parent_orch(orch, _args, cfg):
            orch.submit_next_level(handle, TaskArgs(), cfg, worker=worker_id)

        with pytest.raises(RuntimeError, match="RemoteL3Endpoint::run|socket closed|health lane"):
            worker.run(parent_orch)
    finally:
        worker.close()
        daemon.stop()


def test_remote_sim_input_free_is_deferred_until_slot_refs_drop():
    port = _free_tcp_port()
    daemon = _RemoteL3Daemon(port)
    worker = Worker(level=4, num_sub_workers=0, remote_session_timeout_s=10)
    try:
        daemon.await_ready()
        worker_id = worker.add_remote_worker(
            RemoteWorkerSpec(endpoint=f"127.0.0.1:{port}", platform="a2a3sim", transport="host_tcp")
        )
        handle = worker.register(
            RemoteCallable("tests.ut.py.test_callable_identity:_remote_sum_u8_orch"),
            workers=[worker_id],
        )
        worker.init()

        remote_in = worker.remote_malloc(worker=worker_id, nbytes=4)
        remote_out = worker.remote_malloc(worker=worker_id, nbytes=1)
        src = (ctypes.c_ubyte * 4)(1, 2, 3, 4)
        worker.remote_copy_to(remote_in, src, 4)

        def parent_orch(orch, _args, cfg):
            task_args = TaskArgs()
            task_args.add_tensor(
                RemoteTensorRef(remote_in, shape=(4,), dtype=DataType.UINT8),
                TensorArgType.INPUT,
            )
            task_args.add_tensor(
                RemoteTensorRef(remote_out, shape=(1,), dtype=DataType.UINT8),
                TensorArgType.OUTPUT,
            )
            orch.submit_next_level(handle, task_args, cfg, worker=worker_id)
            worker.remote_free(remote_in)

        worker.run(parent_orch)
        assert remote_in.released

        dst = (ctypes.c_ubyte * 1)()
        worker.remote_copy_from(remote_out, dst, 1)
        assert bytes(dst) == b"\x0a"
        worker.remote_free(remote_out)
    finally:
        worker.close()
        daemon.stop()


def test_remote_sim_host_inline_descriptor_roundtrip():
    port = _free_tcp_port()
    daemon = _RemoteL3Daemon(port)
    worker = Worker(level=4, num_sub_workers=0, remote_session_timeout_s=10)
    try:
        daemon.await_ready()
        worker_id = worker.add_remote_worker(
            RemoteWorkerSpec(endpoint=f"127.0.0.1:{port}", platform="a2a3sim", transport="host_tcp")
        )
        handle = worker.register(
            RemoteCallable("tests.ut.py.test_callable_identity:_remote_sum_u8_orch"),
            workers=[worker_id],
        )
        worker.init()

        remote_out = worker.remote_malloc(worker=worker_id, nbytes=1)

        def parent_orch(orch, _args, cfg):
            task_args = TaskArgs()
            task_args.add_tensor(
                RemoteTensorRef.host_inline(b"\x01\x02\x03\x04", shape=(4,), dtype=DataType.UINT8),
                TensorArgType.INPUT,
            )
            task_args.add_tensor(
                RemoteTensorRef(remote_out, shape=(1,), dtype=DataType.UINT8),
                TensorArgType.OUTPUT,
            )
            orch.submit_next_level(handle, task_args, cfg, worker=worker_id)

        worker.run(parent_orch)

        dst = (ctypes.c_ubyte * 1)()
        worker.remote_copy_from(remote_out, dst, 1)
        assert bytes(dst) == b"\x0a"
        worker.remote_free(remote_out)
    finally:
        worker.close()
        daemon.stop()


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
    worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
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
        guard_name = "_chip_registry_guard"
    else:
        worker = Worker(level=4, deployment={"children": [{"num_sub_workers": 1}]})
        assert worker._nested_mpi_subworker_parents() == (0,)
        target = len
        guard_name = "_python_registry_guard"
    fake = FakeRemoteRegistry()
    worker._worker = fake  # type: ignore[assignment]
    worker._lifecycle = worker_mod._Lifecycle.READY
    previous = worker.register(target) if operation == "unregister" else None
    controls.clear()
    guard_for_digest = getattr(worker, guard_name, contextlib.nullcontext)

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

    monkeypatch.setattr(worker, guard_name, observe_guard, raising=False)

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
        monkeypatch.setattr(
            worker, "_inner_registry_entries_for_spec", MagicMock(side_effect=ValueError("payload failed"))
        )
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


def test_local_chip_unregister_error_allows_reregistration(capsys):
    worker = Worker(level=3, device_ids=[0], num_sub_workers=0, platform="a2a3sim")
    native = MagicMock()
    native.broadcast_register_all.return_value = []
    native.broadcast_unregister_all.return_value = ["local chip unregister failed"]
    worker._worker = native
    worker._lifecycle = worker_mod._Lifecycle.READY
    chip = ChipCallable.build(signature=[], func_name="x", binary=b"\x01", children=[])

    first = worker.register(chip)
    worker.unregister(first)
    second = worker.register(chip)

    assert second.digest == first.digest
    assert native.broadcast_register_all.call_count == 2
    assert "local chip unregister failed" in capsys.readouterr().err


def test_remote_register_prepare_exception_marks_hash_uncertain():
    class FailingPrepareWorker:
        def remote_prepare_register(self, *args):
            raise RuntimeError("prepare transport failed")

    worker = Worker(level=4, num_sub_workers=0)
    worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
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
    worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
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
    worker_id = worker.add_remote_worker(RemoteWorkerSpec(endpoint="127.0.0.1:19073", platform="a2a3sim"))
    handle = worker.register(RemoteCallable(_REMOTE_NOOP_ORCH_TARGET), workers=[worker_id])
    worker._lifecycle = worker_mod._Lifecycle.READY
    worker._worker = FailingUnregisterWorker()  # type: ignore[assignment]

    worker.unregister(handle)

    assert handle.digest in worker._uncertain_hashids
    assert handle.digest not in worker._identity_registry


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
