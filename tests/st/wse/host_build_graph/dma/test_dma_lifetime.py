# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Hold a real native DMA copy in flight and verify source allocation ownership."""

import os
import selectors
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType

from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.host_build_graph.shared_gm import program
from tests.st.wse.host_build_graph.shared_gm.test_gm_grants import read

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
]


def upload(worker, address, data):
    buffer = worker.create_buffer(data.nbytes)
    try:
        buffer.host_view()[:] = data.tobytes()
        worker.copy_to(address, buffer)
    finally:
        worker.release_buffer(buffer)


def verify_lifetime(platform, devices):
    arrival_read, arrival_write = os.pipe()
    gate_read, gate_write = os.pipe()
    os.environ["SIMPLER_DMA_TEST_ARRIVAL_FD"] = str(arrival_write)
    os.environ["SIMPLER_DMA_TEST_GATE_FD"] = str(gate_read)
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=platform,
        runtime="host_build_graph",
    )
    entry = program.register(worker, platform)
    try:
        worker.init()
        memory = worker.device_memory(worker_id=0)
        consumer = len(devices) - 1
        target = worker.device_memory(worker_id=consumer)
        page = os.sysconf("SC_PAGE_SIZE")
        padding = (page - 4096 + 512) // 4
        memory.alloc_local([2], shape=(padding,), dtype=DataType.INT32)
        target.alloc_local([6], shape=(padding,), dtype=DataType.INT32)
        source = memory.alloc_local([2], shape=(1024,), dtype=DataType.INT32)[0]
        output = target.alloc_local([6], shape=(1024,), dtype=DataType.INT32)[0]
        for address in (source, output):
            assert address.base // page != (address.base + 4095) // page
        record = target.alloc_local([6], shape=(4,), dtype=DataType.UINT64)[0]
        values = np.arange(1024, dtype=np.int32) + 42
        upload(worker, source, values)
        upload(worker, output, np.full(1024, -999, dtype=np.int32))
        binding = program.Binding(source, output, record, 0, 0)
        args = program.arguments(binding, source, 3, words=values.size)

        def root(orch, _args, _config):
            orch.submit_next_level(entry, args, worker=consumer)

        handle = worker.submit(worker.register(root, kind="orch"))
        with selectors.DefaultSelector() as poller:
            poller.register(arrival_read, selectors.EVENT_READ)
            assert poller.select(30), "native DMA submission was not observed"
        pid = int.from_bytes(os.read(arrival_read, 8), sys.byteorder)
        assert pid, "DMA completed before the test released the engine"
        assert pid == worker._chip_pids[consumer]
        with pytest.raises(RuntimeError, match="in.flight|in flight|referenced|busy"):
            memory.free_local([source])
        with pytest.raises(TimeoutError):
            handle.wait(timeout=0)
        os.write(gate_write, b"x")
        handle.wait(timeout=90)
        assert read(worker, output, 4096) == values.tobytes()
        memory.free_local([source])
        with pytest.raises((ValueError, RuntimeError)):
            source.tensor(shapes=(1024,), dtype=DataType.INT32)
    finally:
        os.write(gate_write, b"x")
        worker.close()
        for fd in (arrival_read, arrival_write, gate_read, gate_write):
            os.close(fd)


def _check_lifetime(tmp_path, st_platform, devices, pytestconfig):
    compiler = KernelCompiler(st_platform)
    library = tmp_path / "copy_gate.so"
    subprocess.run(
        [
            "clang++" if sys.platform == "darwin" else compiler.gxx15.cxx_path,
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_name("copy_gate.cpp")),
            "-ldl",
            "-o",
            str(library),
        ],
        check=True,
        timeout=90,
    )
    env = dict(os.environ)
    preload = "DYLD_INSERT_LIBRARIES" if sys.platform == "darwin" else "LD_PRELOAD"
    env[preload] = str(library) + (":" + env[preload] if env.get(preload) else "")
    # A wheel installation does not add the checkout's test helpers to sys.path.
    result = subprocess.run(
        [sys.executable, "-m", __spec__.name, st_platform, str(RuntimeBuilder._LIB_DIR), *map(str, devices)],
        cwd=pytestconfig.rootpath,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.device_count(1)
def test_cross_core_dma_holds_real_source_through_copy_and_wait_timeout(
    tmp_path, st_platform, st_device_ids, pytestconfig
):
    _check_lifetime(tmp_path, st_platform, st_device_ids, pytestconfig)


if __name__ == "__main__":
    RuntimeBuilder._LIB_DIR = Path(sys.argv[2])
    verify_lifetime(sys.argv[1], [int(value) for value in sys.argv[3:]])
