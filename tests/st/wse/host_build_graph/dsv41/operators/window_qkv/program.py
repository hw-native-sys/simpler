# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from contextlib import contextmanager

import numpy as np
from simpler import Worker
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from .kernels.orchestration.deploy import SOURCE_DIR, build, phases
from .layout import read_layout

LAYOUT = read_layout(SOURCE_DIR / "kernels" / "incore" / "layout.h")


def pack_arenas(inputs, weights, hidden_bf16):
    wq = np.fromfile(weights["projection"] / "w_nz.bin", "u1").reshape(1024, 1280, 32)
    sq = np.fromfile(weights["projection"] / "w_scale.bin", "u1").reshape(20, 32768, 2)
    wkv = np.fromfile(weights["kv_projection"] / "w_nz.bin", "u1").reshape(16, 5120, 32)
    skv = (
        np.fromfile(weights["kv_projection"] / "w_scale.bin", "u1")
        .reshape(80, 512, 2)
        .transpose(1, 0, 2)
        .reshape(512, 160)
    )
    rotation = np.stack(
        [np.fromfile(weights["rotation"] / (n + ".bin"), "<f4").reshape(8, 64)[:, ::2] for n in ("cos", "sin")],
        axis=2,
    )
    prefix = np.asarray([0, *np.cumsum([6036 + 768 * (i == 0) for i in range(80)])], dtype="<u4")
    for rank in range(64):
        arena = bytearray(LAYOUT["ArenaBytes"])

        def put(name, raw):
            offset = LAYOUT[name]
            arena[offset : offset + len(raw)] = raw

        put("Packet", inputs["packet"])
        put("Prefix", prefix.tobytes())
        put("Rotation", rotation.tobytes())
        put("Wq", wq[rank * 16 : (rank + 1) * 16].transpose(1, 0, 2).tobytes())
        put("Sq", sq[:, rank * 512 : (rank + 1) * 512].transpose(1, 0, 2).tobytes())
        if rank < 40:
            put("Norm", hidden_bf16)
            put("Wkv", wkv[:, rank * 128 : (rank + 1) * 128].transpose(1, 0, 2).tobytes())
            put("Skv", skv[:, rank * 4 : (rank + 1) * 4].tobytes())
        yield arena


@contextmanager
def session(device_ids, build_dir, *, reject=False):
    callables = build(build_dir)
    worker = Worker(
        level=3,
        transport="local",
        platform="wsesim",
        runtime="host_build_graph",
        device_ids=device_ids,
        num_sub_workers=0,
    )
    entries = {name: worker.register(value) for name, value in callables.items()}
    try:
        worker.init()
        bases = [[worker.device_memory(worker_id=d).get_base_addr(coreid=c) for c in range(16)] for d in range(4)]
        foreign = worker.device_memory(worker_id=0).get_base_addr(coreid=20)
        gm = [worker.device_memory(worker_id=d).get_base_addr(memory="global") + 4096 for d in range(4)]

        def upload(address, raw):
            buffer = worker.create_buffer(len(raw))
            buffer.shm.buf[: len(raw)] = raw
            worker.copy_to(address, buffer)
            worker.release_buffer(buffer)

        def download(address, nbytes):
            buffer = worker.create_buffer(nbytes)
            worker.copy_from(buffer, address)
            raw = bytes(buffer.shm.buf)
            worker.release_buffer(buffer)
            return raw

        def execute(arenas, output_dir):
            for rank, arena in enumerate(arenas):
                upload(bases[rank % 4][rank // 4], arena)
            for stage, count in [("project_window_q", 16), ("project_window_kv", 10)]:
                for phase in phases(stage):
                    args = []
                    for d in range(4):
                        a = TaskArgs()
                        for c in range(count):
                            address = bases[d][c]
                            if reject and d == 0 and (c == 0) and (stage == "project_window_q"):
                                address = foreign
                            a.add_tensor(
                                address.tensor(shapes=(LAYOUT["ArenaBytes"],), dtype=DataType.UINT8),
                                TensorArgType.INOUT,
                            )
                        if stage == "project_window_kv":
                            a.add_tensor(gm[d].tensor(shapes=(40, 8, 512), dtype=DataType.FLOAT32), TensorArgType.INOUT)
                        if stage == "project_window_kv":
                            a.add_scalar(phase)
                        args.append(a)
                    config = CallConfig()
                    config.enable_chip_swimlane = 2
                    config.output_prefix = str(output_dir / stage / str(phase))

                    def launch(orch, _args, _config):
                        orch.submit_next_level_group(entries[stage], args, config, workers=[0, 1, 2, 3])

                    worker.submit(launch).wait(timeout=600)
            query = []
            codes = []
            scales = []
            sums = []
            for rank in range(64):
                address = bases[rank % 4][rank // 4]
                query.append(
                    (np.frombuffer(download(address + LAYOUT["Query"], 8192), "<u2").astype("<u4") << 16)
                    .view("<f4")
                    .reshape(8, 512)
                )
                if rank < 40:
                    codes.append(np.frombuffer(download(address + LAYOUT["X"], 1024), "u1").reshape(8, 128))
                    scales.append(np.frombuffer(download(address + LAYOUT["Xs"], 32), "u1").reshape(8, 4))
                    sums.append(np.frombuffer(download(address + LAYOUT["Partial"], 16384), "<f4").reshape(8, 512))
            return dict(
                query=np.stack(query), kv_codes=np.stack(codes), kv_scales=np.stack(scales), kv_sum=np.stack(sums)
            )

        yield execute
    finally:
        worker.close()
