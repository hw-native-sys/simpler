#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Two-rank Host URMA GET from file ranges. Prepare and verify outside the device allocation.

Before requesting devices, populate the scene cache from the checkout root with
``python -m simpler_setup.tools.scene_test_compile examples/a5/tensormap_and_ringbuffer/host_comm_domain
--platform a5 --exclude-level 4 --require-pto-isa --manual include``.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import numpy as np
from simpler import FileSource
from simpler.buffer import AccessMode
from simpler.task_interface import AddressSpace, CommBufferSpec, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from simpler_setup.log_config import configure_logging

if __package__:
    from .host_comm_callable import RUNTIME, build_callable
    from .run import INDICES, OUTPUT_BYTES, ROWS, TABLE_BYTES, WIDTH, _read_device, _table
else:
    from host_comm_callable import RUNTIME, build_callable
    from run import INDICES, OUTPUT_BYTES, ROWS, TABLE_BYTES, WIDTH, _read_device, _table


def identity(path):
    info = path.stat()
    return [info.st_dev, info.st_ino, info.st_size, hashlib.sha256(path.read_bytes()).hexdigest()]


OFFSETS = (0, 4096 + 72)


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    manifest = []
    for rank in range(2):
        path = root / f"rank{rank}.bin"
        with path.open("xb") as output:
            output.write(b"\xa7" * OFFSETS[rank])
            output.write(_table(rank, 1).tobytes())
            output.write(b"\x5d" * 4096)
        manifest.append(identity(path))
    (root / "source.json").write_text(json.dumps(manifest))


def run(root, devices):
    assert len(devices) == len(set(devices)) == 2
    subprocess.run(
        [sys.executable, Path(__file__).with_name("probe_host_link.py"), *map(str, devices)], check=True, timeout=30
    )
    configure_logging("info")
    sources = {rank: FileSource(root / f"rank{rank}.bin", nbytes=TABLE_BYTES, offset=OFFSETS[rank]) for rank in (1, 0)}
    worker = Worker(level=3, platform="a5", runtime=RUNTIME, device_ids=devices, num_sub_workers=0)
    entry = worker.register(build_callable())
    live = {}

    def submit(orch, _args, config):
        source = orch.get_or_allocate_domain(
            sources=sources,
            name="file_source",
            members=[0, 1],
            buffers=[CommBufferSpec("table", "float32", ROWS * WIDTH, TABLE_BYTES)],
            memory_source=AddressSpace.HOST,
            workspace_engines=("urma",),
            retain_after_run=True,
        )
        reuse = "source" in live
        if reuse:
            assert live["source"] is source
        live["source"] = source
        target = orch.allocate_domain(
            name=f"hbm_output_{int(reuse)}",
            members=[0, 1],
            window_size=2 * OUTPUT_BYTES,
            retain_after_run=True,
            buffers=[
                CommBufferSpec(name, "float32", len(INDICES) * WIDTH, OUTPUT_BYTES) for name in ("peer", "result")
            ],
        )
        live["target"] = target
        for rank in range(2):
            context = source.local_context(rank)
            table = source.member(rank).buffers["table"]
            assert table.shm is None and table.access == AccessMode.READ and context.actual_window_size == TABLE_BYTES
            args = TaskArgs()
            args.add_tensor(table.tensor((ROWS, WIDTH), DataType.FLOAT32))
            for name in ("peer", "result"):
                output = target.member(rank).buffers[name]
                args.add_tensor(output.tensor((len(INDICES), WIDTH), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
            args.add_scalar(source.device_context(rank, workspace_engines=("urma",)))
            args.add_scalar(1)
            orch.submit_next_level(entry, args, config, worker=rank)

        if reuse:
            source.release()
            assert source.released and not source.freed
            print("PASS reused source and deferred release", flush=True)

    try:
        worker.init()
        scratch = worker.create_buffer(OUTPUT_BYTES)
        submit_entry = worker.register(submit, kind="orch")
        for step in range(2):
            worker.submit(submit_entry).wait()
            assert live["source"].freed == bool(step)
            target = live["target"]
            for rank in range(2):
                for name in ("peer", "result"):
                    data = _read_device(worker, target.member(rank).buffers[name], scratch)
                    (root / f"{step}-{rank}-{name}.bin").write_bytes(data.tobytes())
            target.release()
        assert not worker.live_domains
        print("PASS both runs completed and all domains freed", flush=True)
    finally:
        worker.close()


def verify(root):
    manifest = json.loads((root / "source.json").read_text())
    for rank in range(2):
        peer = 1 - rank
        path = root / f"rank{peer}.bin"
        assert identity(path) == manifest[peer]
        with path.open("rb") as source:
            rows = []
            for row in INDICES:
                source.seek(OFFSETS[peer] + row * WIDTH * 4)
                rows.append(source.read(WIDTH * 4))
        expected = b"".join(rows)
        for step in range(2):
            assert (root / f"{step}-{rank}-peer.bin").read_bytes() == expected
            result = (root / f"{step}-{rank}-result.bin").read_bytes()
            assert result == (np.frombuffer(expected, np.float32) + 1).tobytes()
        print(f"PASS both runs rank={rank} peer={peer} offset={OFFSETS[peer]} bytes={len(expected)} source unchanged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--devices")
    options = parser.parse_args()
    folder = options.directory.resolve()
    if options.action == "prepare":
        prepare(folder)
    elif options.action == "run":
        run(folder, list(map(int, options.devices.split(","))))
    else:
        verify(folder)
