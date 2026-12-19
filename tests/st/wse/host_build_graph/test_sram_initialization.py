# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native consumption of SRAM prepared on permuted Devices and Cores."""

import os
import selectors
import struct
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.wse import SramBinding, exclusive

from tests.st.wse.host_build_graph.scene_helpers import build_callable
from tests.st.wse.host_build_graph.shared_sync.reuse_program import copy_in, copy_out

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def prepare_copy(binding, frame, child, device, core, offset, report_fd, gate_fd):
    source, zero, target = frame + offset, frame + offset + 512, frame + 1280
    data = (np.arange(128, dtype=np.float32) + 1000 * device + core).tobytes()
    view = binding.view(source.tensor((128,), DataType.FLOAT32), child=child, core=core, address=source)
    assert (view.device, view.core, view.base) == (device, core, source.base)
    binding.write(view, data)
    binding.zero(binding.view(zero.tensor((7,), DataType.UINT8), child=child, core=core, address=zero))
    out = binding.view(target.tensor((128,), DataType.FLOAT32), child=child, core=core, address=target)
    binding.runtime_write(out)

    args = TaskArgs()
    args.add_tensor(view.tensor, TensorArgType.INPUT)
    args.add_tensor(out.tensor, TensorArgType.INOUT)
    # The native copy uses Core 6 for stages 2/3 and Core 2 otherwise.
    stage = 3 if view.core == 6 else 0
    for scalar in (report_fd, gate_fd, stage):
        args.add_scalar(scalar)
    expected = bytearray([0xA5] * 2048)
    expected[offset : offset + 519] = data + bytes(7)
    return (view.child, args), (frame, expected, data)


def test_prepared_sram_reaches_native_consumers(st_device_ids, st_platform):
    devices = [st_device_ids[i] for i in (3, 0, 2, 1)]
    with ExitStack() as stack:
        report, gate = os.pipe(), os.pipe()
        for fd in report + gate:
            stack.callback(os.close, fd)

        worker = Worker(
            level=3, platform=st_platform, runtime="host_build_graph", device_ids=devices, num_sub_workers=0
        )
        stack.callback(worker.close)
        signature = [D.IN, D.INOUT] + [D.SCALAR] * 3
        entry = worker.register(
            build_callable(
                st_platform,
                Path(__file__).parent / "shared_sync/kernels",
                "reuse_orchestration.cpp",
                signature,
                [("reuse_copy.cpp", signature)],
            )
        )
        worker.init()
        memories = [worker.device_memory(worker_id=i) for i in range(4)]
        # The first query comes from a peer. The physical owner is still child 0.
        peer = memories[1].get_base_addr(coreid=6, deviceid=devices[0])

        with pytest.raises(ValueError), SramBinding(worker) as invalid:
            invalid.view(peer.tensor((1,), DataType.UINT8), child=1, core=6)
        tasks, outputs = [], []
        with patch.object(worker, "submit", wraps=worker.submit) as submits:
            with SramBinding(worker) as binding:
                for child, device in enumerate(devices):
                    cores = (6, 2) if child % 2 == 0 else (2, 6)
                    frames = memories[child].alloc_local(cores, shape=(2048,), dtype=DataType.UINT8)
                    for core, frame in zip(cores, frames, strict=True):
                        if child == 0 and core == 6:
                            assert frame.base == peer.base
                        copy_in(worker, frame, np.full(2048, 0xA5, dtype=np.uint8))
                        task, output = prepare_copy(
                            binding, frame, child, device, core, 64 * (len(tasks) + 1), report[1], gate[0]
                        )
                        tasks.append(task)
                        outputs.append(output)

            submits.assert_not_called()
            for frame, expected, _ in outputs:
                assert copy_out(worker, frame, 2048) == expected

            def root(orch, _args, config):
                for child, args in tasks:
                    orch.submit_next_level(entry, args, config, worker=child)

            with ThreadPoolExecutor(1) as pool:
                handle = pool.submit(binding.launch, worker, root).result(timeout=30)
            try:
                with selectors.DefaultSelector() as poller:
                    poller.register(report[0], selectors.EVENT_READ)
                    assert poller.select(30), "native reader never reached its gate"
                assert struct.unpack("<IIQ", os.read(report[0], 16))[0] == 1
                with pytest.raises(TimeoutError):
                    handle.wait(timeout=0)
                assert not handle.finalized
                with pytest.raises(RuntimeError):
                    binding.close()
                with pytest.raises(RuntimeError):
                    binding.launch(worker, root)
                with pytest.raises(RuntimeError), exclusive(worker):
                    pytest.fail("Worker available before cleanup")
                with pytest.raises(RuntimeError, match="in-flight"):
                    memories[0].free_local([outputs[0][0]])
            finally:
                os.write(gate[1], b"G" * len(tasks))
                handle.wait(timeout=90)
            submits.assert_called_once()

        with exclusive(worker):
            for frame, expected, payload in outputs:
                expected[1280:1792] = payload
                assert copy_out(worker, frame, 2048) == expected
        binding.close()
