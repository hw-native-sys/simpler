# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""One-root native graph with separate SRAM and granted-GM reuse fences."""

import json
import os
import selectors
import struct
from pathlib import Path

import numpy as np
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable


def copy_in(worker, address, value):
    host = worker.create_buffer(value.nbytes)
    try:
        host.shm.buf[:] = value.tobytes()
        worker.copy_to(address, host)
    finally:
        worker.release_buffer(host)


def copy_out(worker, address, size):
    host = worker.create_buffer(size)
    try:
        worker.copy_from(host, address)
        return bytes(host.shm.buf)
    finally:
        worker.release_buffer(host)


def run(output, platform, device_ids):
    output.mkdir(parents=True, exist_ok=True)
    report_read, report_write = os.pipe()
    gates = [os.pipe() for _ in range(6)]
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in device_ids]),
        platform=platform,
        runtime="host_build_graph",
    )
    native = build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "reuse_orchestration.cpp",
        [D.IN, D.INOUT] + [D.SCALAR] * 3,
        [("reuse_copy.cpp", [D.IN, D.INOUT] + [D.SCALAR] * 3)],
    )
    entry = worker.register(native)
    saved = []
    all_records = []
    try:
        worker.init()
        memories = [worker.device_memory(worker_id=i) for i in range(3)]
        x = memories[1].alloc_local((2,), shape=(128,), dtype=DataType.FLOAT32)[0]
        direct = memories[0].alloc_local((6,), shape=(128,), dtype=DataType.FLOAT32)[0]
        imported = memories[2].alloc_local((6,), shape=(128,), dtype=DataType.FLOAT32)[0]
        a = memories[1].alloc_local((1,), shape=(128,), dtype=DataType.FLOAT32)[0]
        b = memories[1].alloc_local((1,), shape=(128,), dtype=DataType.FLOAT32)[0]
        gm = memories[1].get_base_addr(memory="global") + 8192
        remote_x = memories[0].get_base_addr(deviceid=device_ids[1], coreid=2) + (
            x.base - memories[1].get_base_addr(coreid=2).base
        )

        def tensor(address, count=128):
            return address.tensor(shapes=(count,), dtype=DataType.FLOAT32)

        for batch in range(2):
            expected = np.arange(128, dtype=np.float32) + 211 + batch * 3000
            reused = expected + 10000
            copy_in(worker, a, expected)
            copy_in(worker, b, reused)
            copy_in(worker, gm, np.zeros(1024, dtype=np.float32))
            records = []

            def root(orch, _args, _config):
                domain = orch.get_or_allocate_domain(
                    name="kv",
                    members=[1, 2],
                    bindings={"kv": {"source": tensor(gm, 1024), "reader_ranks": [1]}},
                    retain_after_run=True,
                )
                saved.append(domain)
                alias = domain.member(1).buffers["kv"].tensor(shapes=(128,), dtype=DataType.FLOAT32)
                stages = [
                    (1, tensor(a), tensor(x), "produce"),
                    (1, tensor(x), tensor(gm), "publish"),
                    (0, tensor(remote_x), tensor(direct), "direct-sram"),
                    (2, alias, tensor(imported), "granted-gm"),
                    (1, tensor(b), tensor(x), "reuse-sram"),
                    (1, tensor(b), tensor(gm), "reuse-gm"),
                ]
                handles = []
                for index, (child, source, target, name) in enumerate(stages):
                    args = TaskArgs()
                    args.add_tensor(source, TensorArgType.INPUT)
                    args.add_tensor(target, TensorArgType.INOUT)
                    for scalar in (report_write, gates[index][0], index):
                        args.add_scalar(scalar)
                    if index == 4:
                        args.add_dep(handles[1], handles[2])
                    elif index == 5:
                        args.add_dep(handles[3])
                    config = CallConfig()
                    config.enable_chip_swimlane = 2
                    config.output_prefix = str(output / f"batch{batch}" / name)
                    handles.append(orch.submit_next_level(entry, args, config, worker=child))

            task = worker.submit(root)

            def wait(phase, stage):
                with selectors.DefaultSelector() as selector:
                    selector.register(report_read, selectors.EVENT_READ)
                    while not any(p == phase and s == stage for p, s, _ in records):
                        assert selector.select(timeout=30), (phase, stage, records)
                        raw = os.read(report_read, 16)
                        assert len(raw) == 16
                        records.append(struct.unpack("<IIQ", raw))

            def release(stage):
                os.write(gates[stage][1], b"G")

            completed = False
            try:
                wait(1, 0)
                release(0)
                wait(2, 0)
                wait(1, 1)
                wait(1, 2)
                release(1)
                release(2)
                wait(2, 1)
                wait(2, 2)
                wait(1, 3)
                wait(1, 4)
                release(4)
                wait(2, 4)
                release(3)
                wait(2, 3)
                wait(1, 5)
                release(5)
                wait(2, 5)
                task.wait(timeout=60)
                completed = True
            finally:
                if not completed:
                    for _, write_fd in gates:
                        os.write(write_fd, b"G")
            times = {(p, s): t for p, s, t in records}
            for producer, consumer in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 4), (3, 5)):
                assert times[2, producer] <= times[1, consumer], (producer, consumer, records)
            assert times[2, 4] < times[2, 3]
            assert copy_out(worker, direct, 512) == expected.tobytes()
            assert copy_out(worker, imported, 512) == expected.tobytes()
            assert copy_out(worker, x, 512) == reused.tobytes()
            assert copy_out(worker, gm, 512) == reused.tobytes()
            assert copy_out(worker, gm + 512, 3584) == bytes(3584)
            all_records.append({"batch": batch, "clock": "CLOCK_MONOTONIC", "records": records})
        assert saved[0] is saved[1]
        saved[0].release()
        assert saved[0].freed
        (output / "result.json").write_text(json.dumps({"status": "PASS", "events": all_records}, indent=2) + "\n")
    finally:
        worker.close()
        for read_fd, write_fd in gates:
            os.close(read_fd)
            os.close(write_fd)
        os.close(report_read)
        os.close(report_write)
