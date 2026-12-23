# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Cross-rank publications must stay reachable from synchronous waiters."""

import json

import pytest
import torch
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, CommBufferSpec, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from simpler_setup.scene_test import _pto_isa_compile_cache_token, compile_chip_callable_spec

from .helpers import HERE, SIGNAL_WORDS, close_after_failure, l3_case, stage

pytestmark = [
    pytest.mark.platforms(["a5sim", "a5"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(2),
]


def compile_phase_anchor(platform, entry="aicpu_orchestration_entry"):
    spec = {
        "orchestration": {
            "source": str(HERE / "kernels/orchestration/phase_anchor.cpp"),
            "function_name": entry,
            "signature": [D.INOUT, D.INOUT, D.SCALAR, D.SCALAR],
        },
        "incores": [
            {
                "func_id": 0,
                "source": str(HERE / "kernels/aiv/phase_anchor.cpp"),
                "core_type": "aiv",
                "signature": [D.INOUT] * 2,
            }
        ],
    }
    if entry != "aicpu_orchestration_entry":
        for func_id, kind in enumerate(("aic", "aiv"), 1):
            spec["incores"].append(
                {
                    "func_id": func_id,
                    "source": str(HERE / "kernels/wave_join.cpp"),
                    "core_type": kind,
                    "signature": [],
                }
            )
    if entry in ("cube_collect_entry", "cube_exit_entry"):
        spec["incores"].append({**spec["incores"][0], "func_id": 3, "core_type": "aic"})
    return compile_chip_callable_spec(
        spec, platform, "host_build_graph", (str(HERE), platform, "phase_anchor", entry, _pto_isa_compile_cache_token())
    )


@l3_case
def test_graph_phase_anchor_peer_wait_cold_and_hot(st_platform, st_device_ids):
    # Reuse one domain across the cold and trained Graph calendars.
    _run_peer_wait(st_platform, st_device_ids, compile_phase_anchor(st_platform), rounds=6)


@l3_case
@pytest.mark.platforms(["a5"])
@pytest.mark.parametrize(
    "entry,waiter,sender,producer,reader",
    [
        ("vector_wave_entry", 2, 4, 2, 3),
        ("graph_wave_entry", 2, 4, 2, 3),
        ("cube_collect_entry", 3, 6, 3, 4),
        ("cube_exit_entry", 4, 8, 7, 8),
    ],
)
def test_full_vector_wave_allows_independent_peer_publication(
    st_platform, st_device_ids, tmp_path, entry, waiter, sender, producer, reader
):
    callable_ = compile_phase_anchor(st_platform, entry)
    _run_peer_wait(st_platform, st_device_ids, callable_, rounds=1, capture=tmp_path)

    # Compare only timestamps from the same device. An early peer can
    # release one waiter before that rank has entered its own sender.
    overlaps = []
    for rank in range(2):
        (path,) = (tmp_path / f"rank_{rank}").rglob("chip_swimlane_records.json")
        rows = json.loads(path.read_text())["aicore_tasks"]

        # The low word holds the local index for both ordinary and Graph tasks.
        by_task = {}
        for row in rows:
            by_task.setdefault(row[1] & 0xFFFFFFFF, []).append(row)

        # In the MIX case only the Cube role of block zero polls the peer.
        wait_rows = [row for row in by_task[waiter] if row[6] == 0]
        if entry == "cube_exit_entry":
            clusters = by_task[0][0][7]
            wait_rows = [row for row in wait_rows if row[0] < clusters]
        (wait_end,) = [row[4] for row in wait_rows]
        send_start = min(row[3] for row in by_task[sender] if row[6] < 2)
        overlaps.append(send_start < wait_end)
        assert min(row[3] for row in by_task[reader]) >= max(row[4] for row in by_task[producer])
    assert any(overlaps)


def _run_peer_wait(st_platform, st_device_ids, callable_, *, rounds, capture=None):
    worker = Worker(
        level=3,
        platform=st_platform,
        runtime="host_build_graph",
        device_ids=list(map(int, st_device_ids[:2])),
        num_sub_workers=0,
    )
    results = [torch.zeros(SIGNAL_WORDS, dtype=torch.int32).share_memory_() for _ in range(2)]
    zeros = torch.zeros(SIGNAL_WORDS, dtype=torch.int32)
    try:
        handle = worker.register(callable_)
        worker.init()
        staging = [worker.create_buffer(SIGNAL_WORDS * 4) for _ in range(2)]
        for buffer in staging:
            stage(buffer, zeros)

        def orchestrate(orch, _args, _config):
            domain = orch.get_or_allocate_domain(
                name="phase_anchor",
                members=[0, 1],
                window_size=SIGNAL_WORDS * 4,
                buffers=[CommBufferSpec(name="signal", dtype="int32", count=SIGNAL_WORDS, nbytes=SIGNAL_WORDS * 4)],
                retain_after_run=True,
            )
            for rank in range(2):
                orch.copy_to(domain[rank].buffers["signal"], staging[rank])
            for rank in range(2):
                args = TaskArgs()
                args.add_tensor(
                    domain[rank].buffers["signal"].tensor((SIGNAL_WORDS,), DataType.INT32), TensorArgType.INOUT
                )
                args.add_tensor(
                    worker.make_tensor_arg(results[rank], (SIGNAL_WORDS,), DataType.INT32), TensorArgType.INOUT
                )
                args.add_scalar(domain.device_context(rank))
                args.add_scalar(rank)
                config = CallConfig()
                config.outer_calendar_hash = 0
                if capture is not None:
                    folder = capture / f"rank_{rank}"
                    folder.mkdir()
                    config.output_prefix = str(folder)
                    config.enable_chip_swimlane = 2
                    config.calendar_pgo_mode = "disabled"
                orch.submit_next_level(handle, args, config, worker=rank)

        orchestrate_entry = worker.register(orchestrate, kind="orch")
        for _ in range(rounds):
            for result in results:
                result.zero_()
            worker.submit(orchestrate_entry, config=CallConfig()).wait(timeout=30)
            assert [int(result[0]) for result in results] == [1, 1]
    finally:
        close_after_failure(worker)
