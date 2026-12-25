# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared device buffer ownership and transport across independent ACL processes."""

import ctypes
import multiprocessing
from contextlib import ExitStack, closing

import _task_interface as native
import pytest
from simpler import Worker, WorkerSpec
from simpler.buffer_export import BufferImportError, BufferMapping


def _consumer(device, exported):
    acl = ctypes.CDLL("libascendcl.so")
    assert acl.aclInit(None) in (0, 100002)
    assert acl.aclrtSetDevice(device) == 0
    try:
        assert exported.handle_type == "fabric"
        for _ in range(2):
            with closing(BufferMapping(exported)) as mapping:
                value = ctypes.c_uint32()
                assert acl.aclrtMemcpy(ctypes.byref(value), 4, ctypes.c_void_p(mapping.base), 4, 2) == 0
                assert value.value == 42
    finally:
        assert acl.aclrtResetDevice(device) == 0


def _check_retry(memory, worker):
    before = worker.committed_device_memory(0)
    for stage in ("unmap", "va_release", "physical_free"):
        buf = memory.malloc(4096, exportable=True)
        allocated = worker.committed_device_memory(0)
        native._region_vmm_test_fail_stage(stage, "before")
        with pytest.raises(RuntimeError):
            memory.free(buf)
        assert worker.committed_device_memory(0) == allocated > before
        memory.free(buf)
        assert worker.committed_device_memory(0) == before


@pytest.mark.manual
@pytest.mark.requires_hardware
@pytest.mark.platforms(["a5"])
def test_fabric_buffer_owner(request):
    device = int(request.config.getoption("--device").split(",")[0].split("-")[0])
    _run_owner(device)


def _run_owner(device):
    worker = Worker(WorkerSpec(2, device_id=device), platform="a5", runtime="host_build_graph")
    worker.init()
    with ExitStack() as cleanup:
        cleanup.callback(worker.close)
        memory = worker.device_memory()
        _check_retry(memory, worker)
        buf = memory.malloc(4096, exportable=True)
        cleanup.callback(memory.free, buf)
        worker.copy_to(buf, bytearray((42, 0, 0, 0)))
        ctx = multiprocessing.get_context("spawn")
        consumers = []
        for _ in range(2):
            exported = worker.export_buffer(buf)
            cleanup.callback(worker.release_export, exported)
            assert exported.handle_type == "fabric" and len(exported.fabric_handle) == 128
            process = ctx.Process(target=_consumer, args=(device, exported))
            process.start()
            cleanup.callback(_reap, process)
            consumers.append(process)
        for process in consumers:
            process.join(timeout=30)
            assert process.exitcode == 0
        with pytest.raises(RuntimeError, match="external"):
            memory.free(buf)


def _reap(process):
    if process.is_alive():
        process.kill()
    process.join()
    process.close()


@pytest.mark.manual
@pytest.mark.requires_hardware
@pytest.mark.platforms(["a2a3", "a5"])
@pytest.mark.parametrize("transport", ["mailbox", "mpi"])
def test_shared_buffer_transport(request, transport):
    device = int(request.config.getoption("--device").split(",")[0].split("-")[0])
    _run_transport(device, transport, request.config.getoption("--platform"))


def _import_buffer(worker, buf, mappings):
    item = worker.export_buffer(buf)
    try:
        mapping = BufferMapping(item)
    except BufferImportError as error:
        mappings.append(error.mapping)
        raise
    except Exception:
        worker.release_export(item)
        raise
    mappings.append(mapping)
    return item


def _retire_imports(worker, mappings):
    while mappings:
        mapping = mappings[-1]
        mapping.close()
        worker.release_export(mapping.exported)
        mappings.pop()


def _run_transport(device, transport, platform):
    runtime = "tensormap_and_ringbuffer" if platform == "a5" and transport == "mpi" else "host_build_graph"
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device)]),
        transport=transport,
        platform=platform,
        runtime=runtime,
    )
    worker.init()
    cleanup = ExitStack()
    mappings = []
    try:
        cleanup.callback(worker.close)
        acl = ctypes.CDLL("libascendcl.so")
        assert acl.aclInit(None) in (0, 100002)
        assert acl.aclrtSetDevice(device) == 0
        cleanup.callback(_reset_device, acl, device)
        memory = worker.device_memory(worker_id=0)
        host = worker.create_buffer(4096)
        cleanup.callback(host.close)
        expected = bytearray([0xA5]) * 4096
        data = bytes(range(256)) * 16
        buffers = []
        for initial in (data, expected):
            buf = memory.malloc(4096, exportable=True)
            cleanup.callback(memory.free, buf)
            buffers.append(buf)
            with host.host_view() as view:
                view[:] = initial
            worker.copy_to(buf, host)
        try:
            for buf in buffers:
                item = _import_buffer(worker, buf, mappings)
                assert item.logical_bytes == 4096
                if platform == "a5":
                    assert item.handle_type == "fabric" and len(item.fabric_handle) == 128
            source, target = mappings
            print("HANDLE", transport, [m.exported.handle_type for m in mappings], flush=True)
            for src, dst, count in ((32, 64, 256), (512, 1024, 128)):
                src_ptr = ctypes.c_void_p(source.base + src)
                dst_ptr = ctypes.c_void_p(target.base + dst)
                assert acl.aclrtMemcpy(dst_ptr, count, src_ptr, count, 4) == 0  # ACL_MEMCPY_DEFAULT
                expected[dst : dst + count] = data[src : src + count]
        finally:
            _retire_imports(worker, mappings)
        worker.copy_from(host, buffers[1])
        with host.host_view() as view:
            assert bytes(view) == expected
    finally:
        # Retry unfinished closes before freeing buffers or resetting the importing context.
        _retire_imports(worker, mappings)
        cleanup.close()


def _reset_device(acl, device):
    assert acl.aclrtResetDevice(device) == 0
