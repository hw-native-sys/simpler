# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native mailbox and control payload lifetimes across Worker processes."""

import subprocess
import sys
import textwrap
from multiprocessing.shared_memory import SharedMemory

import pytest
import simpler.worker as worker_mod
from simpler.worker import _OFF_SHUTDOWN, _mailbox_addr, _mailbox_extent, _mailbox_load_i32, _Worker, mailbox_size
from simpler.wse import chip_arg_limits as limits


@pytest.mark.parametrize("platform", ["a2a3", "a2a3sim", "a5", "a5sim", "a6"])
def test_chip_mailbox_uses_inline_args(platform):
    size, capacity, offsets = worker_mod._chip_mailbox_layout(2, platform)
    assert size == mailbox_size(2)
    assert capacity == worker_mod.MAILBOX_ARGS_CAPACITY
    assert list(offsets) == [
        (i + 1) * worker_mod.MAILBOX_FRAME_SIZE + worker_mod._OFF_TASK_ARGS_BLOB
        for i in range(worker_mod.MAILBOX_REQUEST_FRAMES)
    ]


def test_wse_chip_mailbox_reserves_one_blob_per_request_frame():
    grant = 2
    size, capacity, offsets = worker_mod._chip_mailbox_layout(grant, "wsesim")
    # Two int32 counts, 168-byte Tensor descriptors and uint64 scalar values.
    assert capacity == 8 + 168 * limits.MAX_TENSOR_ARGS + 8 * limits.MAX_SCALAR_ARGS
    assert len(offsets) == worker_mod.MAILBOX_REQUEST_FRAMES
    assert list(offsets) == [mailbox_size(grant) + i * capacity for i in range(len(offsets))]
    assert offsets[-1] + capacity == size
    # The child can grant fewer slots than the parent requested.
    assert size <= worker_mod._chip_mailbox_layout(grant + 1, "wsesim")[0]
    original = SharedMemory(create=True, size=size)
    native = _Worker(3, 65536)
    try:
        address = native._map_mailbox(original._fd, size)
        with pytest.raises(ValueError, match="mailbox bytes"):
            native.add_next_level_worker(address, size - 1, -1, grant, True, "wsesim")
        native.add_next_level_worker(address, size, -1, grant, True, "wsesim")
        native.init()
    finally:
        native.close()
        original.close()
        original.unlink()


def test_dynamic_registration_leaves_no_child_cleanup(tmp_path):
    script = textwrap.dedent(
        """
        import sys
        from pathlib import Path
        from simpler import Worker, WorkerSpec

        result = Path(sys.argv[1])
        with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")])) as worker:
            worker.init()
            worker.run(worker.register(lambda orch, args, cfg: None, kind="orch"))
            handle = worker.register(lambda args: result.write_text("ran"),kind="sub")
            worker.run(worker.register(lambda orch, args, cfg: orch.submit_sub(handle), kind="orch"))
        """
    )
    marker = tmp_path / "result"
    result = subprocess.run(
        [sys.executable, "-c", script, str(marker)], check=False, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
    assert marker.read_text() == "ran"
    assert "resource_tracker" not in result.stderr, result.stderr


@pytest.mark.parametrize("destroy", ["close", "destructor", "interpreter"])
def test_retained_worker_outlives_python_mailbox_mapping(destroy):
    script = textwrap.dedent(
        """
        import os
        from simpler import Worker, WorkerSpec

        worker = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), heap_ring_size=65536)
        worker.init()
        def refuse_cleanup():
            raise RuntimeError("injected unconfirmed Host recovery")
        worker._close_host_group_mappings = refuse_cleanup
        try:
            worker.close()
        except RuntimeError as error:
            assert "injected unconfirmed Host recovery" in str(error)
        else:
            raise AssertionError("cleanup must refuse")
        native = worker._worker
        assert native is not None and worker._sub_pids
        for shm in worker._sub_shms:
            shm.close()
            shm.unlink()
        print("caller mapping released; native Worker retained", flush=True)
        """
    )
    if destroy == "close":
        script += "native.close()\n"
    elif destroy == "destructor":
        script += "worker._worker = None\nworker._orch = None\ndel native\n"
    if destroy != "interpreter":
        script += "\nfor pid in worker._sub_pids:\n    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0\n"
    result = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True, timeout=30)
    assert "caller mapping released; native Worker retained" in result.stdout, result.stdout + result.stderr
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("endpoint", ["sub", "chip", "nested"])
def test_native_mailbox_mapping_survives_closed_descriptor(endpoint):
    original = SharedMemory(create=True, size=mailbox_size(1))
    observer = SharedMemory(name=original.name)
    native = _Worker(3, 65536)
    try:
        extent = _mailbox_extent(original)
        address = native._map_mailbox(original._fd, extent)
        assert address != _mailbox_addr(original)
        if endpoint == "sub":
            native.add_sub_worker(address, extent)
        elif endpoint == "chip":
            native.add_next_level_worker(address, extent)
        else:
            native.add_next_level_worker_at(7, address, extent)
        native.init()
        original.close()
        original.unlink()
        native.close()
        assert _mailbox_load_i32(_mailbox_addr(observer) + _OFF_SHUTDOWN) == 1
    finally:
        native.close()
        original.close()
        observer.close()
        try:
            original.unlink()
        except FileNotFoundError:
            pass


def test_native_mailbox_rejects_invalid_backing():
    original = SharedMemory(create=True, size=4096)
    native = _Worker(3, 65536)
    try:
        for extent in (0, original.size + 1):
            with pytest.raises(ValueError, match="extent"):
                native._map_mailbox(original._fd, extent)
        with pytest.raises(RuntimeError, match="fstat"):
            native._map_mailbox(-1, original.size)
        native.init()
        with pytest.raises(RuntimeError, match="after init"):
            native._map_mailbox(original._fd, original.size)
    finally:
        native.close()
        original.close()
        original.unlink()
