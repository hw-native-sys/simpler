# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native private LINX tiles, selected physical PEs and WSE payload ownership."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from simpler_setup.runtime_builder import RuntimeBuilder
from simpler_setup.tools.wse.group_trace import generate_group_trace
from tests.st.wse.build_profile import L25_CONFIG, build_profile
from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph")]
HERE = Path(__file__).parent
ELEMENTS = 1024
SLOT_BYTES = 16384
ARENA_BYTES = 69760
OBSERVED = 69632


def upload(worker, address, payload):
    buffer = worker.create_buffer(len(payload))
    try:
        buffer.shm.buf[: buffer.nbytes] = payload
        worker.copy_to(address, buffer)
    finally:
        worker.release_buffer(buffer)


def download(worker, address):
    buffer = worker.create_buffer(ARENA_BYTES)
    try:
        worker.copy_from(buffer, address)
        return np.frombuffer(bytes(buffer.shm.buf[: buffer.nbytes]), np.uint8)
    finally:
        worker.release_buffer(buffer)


def verify_sync_capture(output):
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        assert not list(output.rglob("wse_barriers.*.jsonl"))
        return {}
    evidence = generate_group_trace(output)["metadata"]
    assert evidence["status"] == "complete", evidence["diagnostics"]
    assert evidence["kernel_intervals"] == 96
    assert evidence["barrier_rounds"] == 24
    assert evidence["member_waits"] == 96
    return {"group_trace_metadata": evidence}


def run_case(output, platform="wsesim"):
    # Child indices deliberately differ from the physical devices used in group membership.
    devices = [3, 1, 0, 2]
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=platform,
        runtime="host_build_graph",
        transport="mailbox",
    )
    entry = worker.register(
        build_callable(
            platform,
            HERE / "kernels",
            "linx_collective_orch.cpp",
            [D.INOUT] * 3 + [D.SCALAR] * 3,
            [("linx_collective.cpp", [D.INOUT] * 2 + [D.SCALAR] * 5)],
        )
    )
    checked = 0
    try:
        worker.init()
        addresses = {}
        shared = {}
        for child, device in enumerate(devices):
            memory = worker.device_memory(worker_id=child)
            shared[device] = memory.get_base_addr(memory="global") + 8192
            for core in (2, 6):
                address = memory.get_base_addr(coreid=core)
                addresses[device, core] = address
                arena = np.full(ARENA_BYTES, 0xA5, np.uint8)
                arena[65536:69632] = (2 * np.eye(32, dtype=np.float32)).view(np.uint8).reshape(-1)
                upload(worker, address, arena.tobytes())
        upload(worker, shared[0], bytes([0xCC]) * (16 * 4096))
        linear = np.arange(ELEMENTS, dtype=np.float32) % 11

        def launch(orch, _args, _config):
            orch.submit_next_level_group(entry, bindings, config, workers=list(range(4)))

        launch_entry = worker.register(launch, kind="orch")
        for generation in range(3):
            empty = generation == 1
            seed = 17 + 100 * generation
            for phase in (0, 1):
                bindings = []
                for device in devices:
                    args = TaskArgs()
                    for core_rank, core in enumerate((2, 6)):
                        for pe_rank, pe in enumerate((1, 3)):
                            rank = 4 * device + 2 * core_rank + pe_rank
                            values = (linear + seed + 3 * rank).astype(np.float32)
                            # Only inputs change. Output, inbox and shared GM keep the preceding generation.
                            if phase == 0:
                                upload(worker, addresses[device, core] + pe * SLOT_BYTES, values.tobytes())
                        args.add_tensor(
                            addresses[device, core].tensor(shapes=(ARENA_BYTES,), dtype=DataType.UINT8),
                            TensorArgType.INOUT,
                        )
                    args.add_tensor(
                        shared[device].tensor(shapes=(16 * 4096,), dtype=DataType.UINT8), TensorArgType.INOUT
                    )
                    args.add_scalar(generation)
                    args.add_scalar(empty)
                    args.add_scalar(phase)
                    bindings.append(args)
                config = CallConfig()
                config.enable_chip_swimlane = 2
                config.output_prefix = str(output / str(generation) / str(phase))
                worker.submit(launch_entry).wait(timeout=120)
            for device in devices:
                for core_rank, core in enumerate((2, 6)):
                    actual = download(worker, addresses[device, core])
                    for pe_rank, pe in enumerate((1, 3)):
                        rank = 4 * device + 2 * core_rank + pe_rank
                        producer = (rank + 1) % 16
                        producer_pe = 1 if producer % 2 == 0 else 3
                        if empty and pe == 3:
                            expected = np.zeros(ELEMENTS, np.float32)
                        else:
                            prior = (
                                np.zeros(ELEMENTS, np.float32)
                                if empty and producer_pe == 3
                                else (2 * (linear + seed + 3 * producer) + producer_pe)
                            )
                            expected = prior + 1000 * generation + pe
                        start = pe * SLOT_BYTES + 12288
                        np.testing.assert_array_equal(actual[start : start + 4096].view(np.float32), expected)
                        obs = actual[OBSERVED + 32 * pe : OBSERVED + 32 * pe + 20].view(np.uint32).tolist()
                        assert obs == [core, pe, pe, rank, generation]
                        checked += 1
                    for pe in (0, 2):
                        assert np.all(actual[pe * SLOT_BYTES : (pe + 1) * SLOT_BYTES] == 0xA5)
        result = dict(
            status="PASS",
            physical_devices=devices,
            cores=[2, 6],
            physical_PEs=[1, 3],
            native_LINX_TLOAD_TMATMUL_TSTORE=True,
            private_tile_results_exact=True,
            LINX_PE_index_equals_physical_PE=True,
            own_SRAM_DMA_consume=True,
            same_buffers_invocations=3,
            empty_PE3_still_in_all_barriers=True,
            checked_outputs=checked,
        )
        result.update(verify_sync_capture(output))
        output.mkdir(parents=True, exist_ok=True)
        (output / "results.json").write_text(json.dumps(result, indent=2))
        return result
    finally:
        worker.close()


@pytest.mark.usefixtures("shared_domain_profile")
def test_native_linx_device_groups_block_dma(tmp_path, st_platform):
    run_case(tmp_path, st_platform)


if __name__ == "__main__":
    import sys

    output = Path(sys.argv[1]).resolve()
    RuntimeBuilder._LIB_DIR = Path(build_profile(L25_CONFIG, output / "runtime")["lib_dir"])
    print(json.dumps(run_case(output), indent=2))
