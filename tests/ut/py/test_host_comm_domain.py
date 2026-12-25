# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import ctypes
import gc
import importlib
import os
import runpy
import subprocess
import sys
import threading
import weakref
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
from simpler import FileSource, WindowSource
from simpler.buffer import AccessMode, AddressSpace, buffer_reference, wrap_vmm_window
from simpler.comm_domain import DomainConfig, HostBufferMapping
from simpler.orchestrator import Orchestrator
from simpler.task_interface import CommDomainHandle
from simpler.window_source import decode_window_source
from simpler.worker import Worker


@pytest.mark.ut_arches("a5")
def test_standalone_prepare_uses_scene_cache_without_pytest(monkeypatch):
    from examples.a5.tensormap_and_ringbuffer.host_comm_domain.test_host_comm_domain import (  # noqa: PLC0415
        TestHostCommDomain,
    )

    driver = Path(__file__).resolve().parents[3] / "examples/a5/tensormap_and_ringbuffer/host_comm_domain/run.py"
    scene_test_module = importlib.import_module("simpler_setup.scene_test")
    with patch.object(scene_test_module, "compile_chip_callable_spec") as compile_chip:
        TestHostCommDomain._compile_l3_callables("a5")
        compile_chip.assert_called_once()
        args = compile_chip.call_args.args
        compile_chip.reset_mock()

        monkeypatch.syspath_prepend(str(driver.parent))
        monkeypatch.setattr(sys, "argv", [str(driver), "--prepare"])
        with patch.dict(sys.modules, {"pytest": None, TestHostCommDomain.__module__: None}):
            runpy.run_path(str(driver), run_name="__main__")

        compile_chip.assert_called_once_with(*args)


@pytest.mark.ut_arches("a5")
def test_standalone_driver_prefers_checkout_over_installed_setup(tmp_path, monkeypatch):
    driver = Path(__file__).resolve().parents[3] / "examples/a5/tensormap_and_ringbuffer/host_comm_domain/run.py"
    installed_setup = tmp_path / "simpler_setup"
    installed_setup.mkdir()
    (installed_setup / "__init__.py").write_text("raise AssertionError('driver selected the installed cache root')")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    subprocess.run([sys.executable, str(driver), "--help"], cwd=tmp_path, check=True)


@pytest.mark.parametrize(("rc", "link"), [(107001, -1), (0, 9)], ids=["query_failure", "unknown_link"])
@pytest.mark.ut_arches("a5")
def test_pcie_first_device_does_not_mask_second_device_error(monkeypatch, rc, link):
    probe = (
        Path(__file__).resolve().parents[3] / "examples/a5/tensormap_and_ringbuffer/host_comm_domain/probe_host_link.py"
    )
    acl = Mock()
    acl.aclInit.return_value = acl.aclFinalize.return_value = 0

    def query(device, attr, result):
        assert attr == 408
        ctypes.cast(result, ctypes.POINTER(ctypes.c_int64))[0] = {2: 0, 7: link}[device]
        return 0 if device == 2 else rc

    acl.aclrtGetDeviceInfo.side_effect = query
    monkeypatch.setattr(ctypes, "CDLL", lambda _: acl)
    monkeypatch.setattr(sys, "argv", [str(probe), "2", "7"])

    with pytest.raises(RuntimeError, match=rf"device=7, rc={rc}, value={link}"):
        runpy.run_path(str(probe), run_name="__main__")
    assert [call.args[0] for call in acl.aclrtGetDeviceInfo.call_args_list] == [2, 7]
    acl.aclFinalize.assert_called_once_with()


def test_file_sources_follow_members_and_snapshot_identity(tmp_path):
    path = tmp_path / "table.bin"
    path.write_bytes(bytes(256))

    class WritableClaim(FileSource):
        access = AccessMode.READWRITE

    source = WritableClaim(path, offset=72, nbytes=128)
    assert isinstance(source, WindowSource)
    sources = {1: FileSource(path, nbytes=128), 0: source}

    def capture(size=None):
        return DomainConfig.capture([0, 1], size, [], True, (), ("urma",), AddressSpace.HOST, sources=sources)

    original = capture()
    assert original.window_size == 128
    assert not original.difference(capture(128))
    assert original.sources[0].access == AccessMode.READ
    args = [decode_window_source(item.payload + bytes(32)) for item in original.sources]
    assert [arg["host_file_offset"] for arg in args] == [72, 0]
    assert args[0]["host_file_path"] == str(path.resolve())
    assert args[0]["host_file_inode"] == path.stat().st_ino
    sources[0] = sources[1]
    assert original.difference(capture()).startswith("sources:")
    sources[0] = source
    path.rename(tmp_path / "old.bin")
    path.write_bytes(bytes(256))
    assert original.difference(capture()).startswith("sources:")


def test_file_sources_reject_invalid_requests(tmp_path):
    path = tmp_path / "table.bin"
    path.write_bytes(bytes(256))
    source = FileSource(path, nbytes=128)

    def capture(sources, size=None, engines=("urma",), space=AddressSpace.HOST):
        return DomainConfig.capture([0, 1], size, [], True, (), engines, space, sources=sources)

    valid = {0: source, 1: source}
    for bad in ({}, {0: source}, {**valid, 2: source}, {0: source, 2: source}):
        with pytest.raises(ValueError, match="members"):
            capture(bad)
    for bad in ([source, source], {0: source, 1: (path, 0, 128)}):
        with pytest.raises(TypeError, match="sources"):
            capture(bad)
    with pytest.raises(ValueError, match="window_size"):
        capture(valid, 64)
    with pytest.raises(ValueError, match="nbytes"):
        capture({0: source, 1: FileSource(path, nbytes=64)})
    with pytest.raises(ValueError, match="HOST"):
        capture(valid, space=AddressSpace.DEVICE)
    with pytest.raises(ValueError, match="URMA"):
        capture(valid, engines=())
    for offset, length in ((-1, 128), (129, 128), (0, 0), (0, 65)):
        with pytest.raises(ValueError):
            capture(dict.fromkeys(valid, FileSource(path, offset=offset, nbytes=length)))
    with pytest.raises(ValueError, match="regular file"):
        capture(dict.fromkeys(valid, FileSource(tmp_path, nbytes=128)))
    data = capture(valid).sources[0].payload
    for bad in (data[:2], data[:-1], b"X" + data[1:], data + b"X"):
        with pytest.raises(ValueError, match="source"):
            decode_window_source(bad)


def test_file_sources_resolve_public_worker_ids(tmp_path):
    worker = Worker(level=3, platform="a5", runtime="tensormap_and_ringbuffer", device_ids=[4, 5])
    worker._next_level_slots = {17: 0, 42: 1}
    path = tmp_path / "weights.bin"
    path.write_bytes(bytes(256))
    sources = {42: FileSource(path, offset=128, nbytes=128), 17: FileSource(path, nbytes=128)}
    config = worker._domain_config([17, 42], None, [], True, ("urma",), AddressSpace.HOST, sources)
    assert config.members == (0, 1)
    assert [decode_window_source(src.payload)["host_file_offset"] for src in config.sources] == [0, 128]
    with pytest.raises(ValueError, match="unknown NEXT_LEVEL"):
        worker._domain_config([17, 42], None, [], True, ("urma",), AddressSpace.HOST, {4: sources[17], 5: sources[42]})
    worker._mpi_direct_worker_ids = [1]
    with pytest.raises(ValueError, match="local mailbox"):
        worker._domain_config([17, 42], None, [], True, ("urma",), AddressSpace.HOST, sources)


def test_sources_exclude_initialization_and_gm_bindings():
    worker = Worker(level=3, platform="a5", runtime="tensormap_and_ringbuffer", device_ids=[0])
    orch = Orchestrator(Mock(), worker)
    for allocate in (orch.allocate_domain, orch.get_or_allocate_domain):
        source = FileSource("unused", nbytes=128)
        with pytest.raises(ValueError, match="sources cannot be combined"):
            allocate(name="table", members=[0], sources={0: source}, bindings={})
        with pytest.raises(ValueError, match="sources cannot be combined"):
            allocate(name="table", members=[0], sources={0: source}, initializer=Mock())


def test_memory_source_is_part_of_reuse_identity():
    config = DomainConfig.capture([0, 1], 4096, [], True, (), ("urma",))
    host = DomainConfig.capture([0, 1], 4096, [], True, (), ("urma",), AddressSpace.HOST)
    assert config.memory_source == AddressSpace.DEVICE
    assert config.difference(host).startswith("memory_source:")
    assert host.difference(host) == ""
    with pytest.raises(ValueError, match="memory_source"):
        DomainConfig.capture([0], 4096, [], True, (), memory_source="host")


@pytest.mark.parametrize(
    "platform,runtime,engines,accepted",
    [
        ("a5", "tensormap_and_ringbuffer", (), True),
        ("a5", "tensormap_and_ringbuffer", ("urma",), True),
        ("a5", "host_build_graph", (), True),
        ("a5", "host_build_graph", ("urma",), True),
        ("a5", "unknown", (), False),
        ("a2a3", "tensormap_and_ringbuffer", (), True),
        ("a2a3", "tensormap_and_ringbuffer", ("urma",), False),
        ("a2a3sim", "tensormap_and_ringbuffer", (), False),
        ("a5sim", "tensormap_and_ringbuffer", (), False),
        ("a5", "tensormap_and_ringbuffer", ("sdma",), False),
        ("a5", "tensormap_and_ringbuffer", ("rdma",), False),
    ],
)
def test_host_domain_capability_before_backend(platform, runtime, engines, accepted):
    owner = Worker(level=3, platform=platform, runtime=runtime, device_ids=[0, 1])

    def call():
        return owner._domain_config([0, 1], 4096, [], True, engines, AddressSpace.HOST)

    if accepted:
        assert call().memory_source == AddressSpace.HOST
    else:
        with pytest.raises(ValueError, match="Host-source"):
            call()


def test_mpi_slice_close_preserves_sibling_host_mapping(native_host_memory):
    owner = native_host_memory()
    mapping = HostBufferMapping(owner.name, owner.size)
    domain = CommDomainHandle(name="host", _release_fn=lambda _: mapping.close(), memory_source=AddressSpace.HOST)
    domain._host_mappings.append(mapping)
    first, sibling = (
        buffer_reference(wrap_vmm_window(0x100000 + i * 64, 64, b"hosttest", i + 1, "L3", owner_worker_id=0))
        for i in range(2)
    )
    first.shm = sibling.shm = mapping
    try:
        with pytest.raises(ValueError, match="domain.release"):
            first.close()
        assert not first.closed and sibling.shm.buf is not None
        sibling.shm.buf[64] = 42
        assert owner.buf[64] == 42
    finally:
        domain.release()
    assert domain.released and mapping.buf is None


def test_cpu_window_exports_prevent_domain_release(native_host_memory):
    owner = native_host_memory()
    mapping = HostBufferMapping(owner.name, owner.size)
    domain = CommDomainHandle(name="host", _release_fn=lambda _: mapping.close(), memory_source=AddressSpace.HOST)
    domain._host_mappings.append(mapping)
    buf = wrap_vmm_window(0x100080, 64, b"hosttest", 1, "L3", owner_worker_id=0)
    buf.shm = mapping
    assert isinstance(buf.shm, SharedMemory)
    assert buf.shm.buf is not None
    assert len(buf.shm.buf) == owner.size
    exported = buf.shm.buf[128:192]
    try:
        exported[:] = b"a" * 64
        assert bytes(owner.buf[128:192]) == b"a" * 64
        assert bytes(owner.buf[:128]) == bytes(128)
        owner.buf[130] = 42
        assert exported[2] == 42
        with pytest.raises(ValueError, match="domain.release"):
            buf.close()
        with pytest.raises(RuntimeError, match="belongs to L2"):
            buf.shm.unlink()
        assert not buf.closed and buf.shm.buf is not None
        with pytest.raises(BufferError, match="export"):
            domain.release()
        assert not domain.released
        assert exported[2] == 42
        exported[3] = 43
        assert owner.buf[131] == 43
    finally:
        exported.release()
        domain.release()
    assert domain.released and buf.shm.buf is None


@pytest.mark.parametrize("kind", ["ndarray", "numpy_slice", "frombuffer", "memoryview_slice"])
def test_cpu_exports_pin_mapping_until_last_derivative_is_dropped(native_host_memory, kind):
    owner = native_host_memory()
    mapping = HostBufferMapping(owner.name, owner.size)
    assert mapping.buf is not None
    if kind == "memoryview_slice":
        view = mapping.buf[4:12]
    elif kind == "frombuffer":
        view = np.frombuffer(mapping.buf, dtype=np.int32)[1:3]
    else:
        view = np.ndarray((8,), dtype=np.int32, buffer=mapping.buf)
        if kind == "numpy_slice":
            view = view[1:3]
    try:
        with pytest.raises(BufferError, match="export"):
            mapping.close()
        # Only touch the view after checking that close really was refused.
        view[0] = 17
        assert view[0] == 17
        assert mapping.buf is not None
    finally:
        del view
        mapping.close()
    assert mapping.buf is None


def test_domain_release_checks_all_rank_exports_before_any_close(native_host_memory):
    owners = [native_host_memory(), native_host_memory()]
    mappings = [HostBufferMapping(owner.name, owner.size) for owner in owners]
    calls = []

    def release(_):
        calls.append("release")
        for mapping in mappings:
            mapping.close()

    domain = CommDomainHandle(name="host", _release_fn=release, memory_source=AddressSpace.HOST)
    domain._host_mappings.extend(mappings)
    view = np.ndarray((8,), dtype=np.int32, buffer=mappings[1].buf)[1:3]
    try:
        with pytest.raises(BufferError, match="export"):
            domain.release()
        assert not domain.released and calls == []
        first_export = mappings[0].buf
        assert first_export is not None
        with first_export as first:
            first[0] = 23
        assert owners[0].buf[0] == 23
    finally:
        del view
        domain.release()
    assert calls == ["release"]


def test_numpy_slice_keeps_borrow_after_original_memoryview_is_released(native_host_memory):
    owner = native_host_memory()
    mapping = HostBufferMapping(owner.name, owner.size)
    assert mapping.buf is not None
    with mapping.buf as exported:
        array = np.ndarray((8,), dtype=np.int32, buffer=exported)
        view = array[1:3]
    del array
    try:
        with pytest.raises(BufferError, match="export"):
            mapping.close()
        view[:] = 29
        assert bytes(owner.buf[4:12]) == np.array([29, 29], dtype=np.int32).tobytes()
    finally:
        del view
        mapping.close()


def test_last_numpy_export_releases_mapping_after_owner_reference_is_dropped(native_host_memory):
    owner = native_host_memory()
    mapping = HostBufferMapping(owner.name, owner.size)
    backing = mapping._mmap
    owner_ref = weakref.ref(mapping)
    view = np.ndarray((8,), dtype=np.int32, buffer=mapping.buf)[1:3]
    del mapping
    gc.collect()
    assert owner_ref() is not None and not backing.closed
    view[0] = 43
    del view
    gc.collect()
    assert owner_ref() is None and backing.closed


def test_domain_release_fences_exports_before_backend_call(native_host_memory):
    owner = native_host_memory()
    mapping = HostBufferMapping(owner.name, owner.size)
    entered, finish = threading.Event(), threading.Event()
    errors = []

    def release(_):
        entered.set()
        assert finish.wait(5)
        mapping.close()

    domain = CommDomainHandle(name="host", _release_fn=release, memory_source=AddressSpace.HOST)
    domain._host_mappings.append(mapping)

    def close_domain():
        try:
            domain.release()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=close_domain)
    thread.start()
    try:
        assert entered.wait(5)
        with pytest.raises(BufferError, match="closing"):
            mapping.buf
    finally:
        finish.set()
        thread.join(5)
    assert not thread.is_alive() and not errors
    assert mapping.buf is None


def test_cpu_import_does_not_unlink_native_owned_name(native_host_memory):
    owner = native_host_memory()
    mapping = HostBufferMapping(owner.name, owner.size)
    mapping.close()
    reopened = HostBufferMapping(owner.name, owner.size)
    reopened.close()
    with pytest.raises(ValueError, match="smaller"):
        HostBufferMapping(owner.name, owner.size + 1)
    reopened = HostBufferMapping(owner.name, owner.size)
    reopened.close()


@pytest.mark.parametrize("close_mapping", [False, True])
def test_borrower_process_exit_keeps_native_backing(native_host_memory, close_mapping):
    owner = native_host_memory()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from simpler.comm_domain import HostBufferMapping; "
            f"shm = HostBufferMapping({owner.name!r}, {owner.size}); "
            "shm.buf[17] = 42; " + ("shm.close()" if close_mapping else ""),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert "resource_tracker" not in result.stderr
    assert owner.buf[17] == 42
    reopened = HostBufferMapping(owner.name, owner.size)
    assert reopened.buf is not None
    assert reopened.buf[17] == 42
    reopened.close()


def test_device_buffer_has_no_cpu_shared_memory():
    buf = wrap_vmm_window(0x100000, 64, b"hosttest", 1, "L3", owner_worker_id=0)
    assert buf.shm is None
