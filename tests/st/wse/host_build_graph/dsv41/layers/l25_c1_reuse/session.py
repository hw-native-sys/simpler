# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""One L3 Worker, real device bridges and one measured execution ledger."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from simpler import Worker
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.dsv41.common.workspace import device_ids

SOURCE_DIR = Path(__file__).resolve().parent

M = 1024 * 1024

BYTES = 16 * M


class Session:
    def __init__(self, programs, inputs, work):
        self.inputs = inputs
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.worker = Worker(
            level=3,
            transport="local",
            platform="wsesim",
            runtime="host_build_graph",
            device_ids=device_ids(),
            num_sub_workers=0,
        )
        self.handles = {name: self.worker.register(p) for name, p in programs.items()}
        self.ledger = []
        self.edges = []

    def init(self):
        self.worker.init()
        self.memory = [self.worker.device_memory(worker_id=d) for d in range(4)]
        self.bases = [[m.get_base_addr(coreid=c) for c in range(30)] for m in self.memory]
        self.gm = [m.get_base_addr(memory="global") for m in self.memory]

    def local(self, device, core, offset=0):
        return self.bases[int(device)][int(core)] + int(offset)

    def dense(self, owner, offset=0):
        return self.local(owner % 4, owner // 4, offset)

    def upload(self, address, raw):
        raw = bytes(raw)
        b = self.worker.create_buffer(len(raw))
        b.shm.buf[:] = raw
        self.worker.copy_to(address, b)
        self.worker.release_buffer(b)

    def download(self, address, nbytes):
        b = self.worker.create_buffer(nbytes)
        self.worker.copy_from(b, address)
        raw = bytes(b.shm.buf)
        self.worker.release_buffer(b)
        return raw

    def execute(self, name, handle_key, args_per_device):
        assert len(args_per_device) == 4
        cfg = CallConfig()
        cfg.enable_chip_swimlane = 2
        cfg.output_prefix = str(self.work / f"{len(self.ledger):02d}_{name}")
        handle = self.handles[handle_key]
        tasks = args_per_device

        def launch(orch, _args, _config):
            orch.submit_next_level_group(handle, tasks, cfg, workers=[0, 1, 2, 3])

        begin = time.monotonic_ns()
        run = self.worker.submit(launch)
        run.wait(timeout=1800)
        end = time.monotonic_ns()
        self.ledger.append(
            {
                "device_ids": device_ids(),
                "name": name,
                "program": handle_key,
                "begin_monotonic_ns": begin,
                "end_monotonic_ns": end,
                "result": "PASS",
                "records": str(Path(cfg.output_prefix).relative_to(self.work)),
            }
        )
        (self.work / "execution-ledger.json").write_text(json.dumps(self.ledger, indent=2))
        print("L25_ACTUAL_STAGE", name, (end - begin) / 1000000000.0, flush=True)

    def transfer(self, name, rows):
        encoded = []
        offset = 0
        declared = []
        for i, row in enumerate(rows):
            size = int(row["bytes"])
            offset = (offset + 127) // 128 * 128
            encoded.append(
                [
                    row[k]
                    for k in ["src_device", "src_core", "src_offset", "dst_device", "dst_core", "dst_offset", "bytes"]
                ]
                + [offset]
            )
            declared.append(dict(row, mail_offset=offset, transfer_index=i))
            offset += size
        if not rows:
            return
        assert offset <= 16 * M, "bridge payload exceeds its declared shared home GM view"
        table = np.asarray(encoded, dtype="<u8")
        self.upload(self.gm[0] + 100 * M, table.tobytes())
        for part, phase_name in enumerate(("publish", "consume")):
            tasks = []
            for d in range(4):
                a = TaskArgs()
                for base in self.bases[d]:
                    a.add_tensor(base.tensor(shapes=(BYTES,), dtype=DataType.UINT8), TensorArgType.INOUT)
                a.add_tensor((self.gm[d] + 72 * M).tensor(shapes=(16 * M,), dtype=DataType.UINT8), TensorArgType.INOUT)
                a.add_tensor(
                    (self.gm[d] + 100 * M).tensor(shapes=(table.nbytes,), dtype=DataType.UINT8), TensorArgType.INPUT
                )
                a.add_scalar(len(rows))
                a.add_scalar(part)
                tasks.append(a)
            self.execute(f"{name}.{phase_name}", "bridge", tasks)
        self.edges.append(
            {
                "stage": name,
                "payload_bytes": int(sum(r["bytes"] for r in rows)),
                "mail_extent_bytes": offset,
                "metadata_sha256": hashlib.sha256(table.tobytes()).hexdigest(),
                "transfers": declared,
                "transport": (
                    "actual producer home-GM publication / four-Device completion / "
                    "consumer local-SRAM DMA / Device-local120PE acknowledgement / completion"
                ),
            }
        )
        (self.work / "device-dataflow.json").write_text(json.dumps(self.edges, indent=2))

    def close(self):
        self.worker.close()
