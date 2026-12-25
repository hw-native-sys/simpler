# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A native second-map failure rolls back the first grant and permits a live retry."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType

from simpler_setup.kernel_compiler import KernelCompiler


def mappings(pid):
    return [
        line for line in Path(f"/proc/{pid}/maps").read_text().splitlines() if line.endswith("/gm") and "r--s" in line
    ]


def verify_rollback(platform, devices):
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=platform,
        runtime="host_build_graph",
    ) as worker:
        worker.init()
        source = worker.device_memory(worker_id=1).get_base_addr(memory="global") + 8192
        host = worker.create_buffer(8192)
        try:
            host.shm.buf[:] = bytes([0x39]) * 8192
            worker.copy_to(source, host)
        finally:
            worker.release_buffer(host)
        before = mappings(worker._chip_pids[2])

        def failing(orch, _args, _config):
            orch.allocate_domain(
                name="rollback",
                members=[1, 2],
                bindings={
                    "first": dict(source=source.tensor(shapes=(1024,), dtype=DataType.INT32), reader_ranks=[1]),
                    "second": dict(
                        source=(source + 4096).tensor(shapes=(1024,), dtype=DataType.INT32), reader_ranks=[1]
                    ),
                },
            )

        try:
            worker.submit(worker.register(failing, kind="orch")).wait(timeout=60)
        except RuntimeError as error:
            assert "native GM grant failed" in str(error), str(error)
        else:
            raise AssertionError("expected a failed second native map")
        assert os.waitid(os.P_PID, worker._chip_pids[2], os.WEXITED | os.WNOHANG | os.WNOWAIT) is None
        assert mappings(worker._chip_pids[2]) == before
        assert not worker.live_domains
        saved = []

        def retry(orch, _args, _config):
            saved.append(
                orch.allocate_domain(
                    name="rollback",
                    members=[1, 2],
                    retain_after_run=True,
                    bindings={
                        "first": dict(source=source.tensor(shapes=(1024,), dtype=DataType.INT32), reader_ranks=[1])
                    },
                )
            )

        worker.submit(worker.register(retry, kind="orch")).wait(timeout=60)
        alias = saved[0].member(1).buffers["first"]
        host = worker.create_buffer(4096)
        try:
            worker.copy_from(host, alias)
            assert bytes(host.shm.buf) == bytes([0x39]) * 4096
            worker.copy_from(host, source)
            assert bytes(host.shm.buf) == bytes([0x39]) * 4096
        finally:
            worker.release_buffer(host)
        saved[0].release()
        assert saved[0].freed and mappings(worker._chip_pids[2]) == before


pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(3, aligned=True),
]


def test_partial_native_map_failure_restores_aliases_and_allows_same_name_retry(tmp_path, st_platform, st_device_ids):
    compiler = KernelCompiler(st_platform)
    library = tmp_path / "gm_map_fault.so"
    subprocess.run(
        [
            compiler.gxx15.cxx_path,
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_name("gm_map_fault.cpp")),
            "-ldl",
            "-o",
            str(library),
        ],
        check=True,
        timeout=90,
    )
    devices = [st_device_ids[2], st_device_ids[0], st_device_ids[1]]
    env = dict(os.environ)
    env["LD_PRELOAD"] = str(library) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), st_platform, *map(str, devices)],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stderr.count("injected second GM grant mmap failure") == 1


if __name__ == "__main__":
    verify_rollback(sys.argv[1], [int(value) for value in sys.argv[2:]])
