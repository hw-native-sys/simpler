# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Application counter publication through independent PE tasks and graph replay."""

import json
from functools import lru_cache
from pathlib import Path

import pytest
import torch
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from tests.st.wse.host_build_graph.fixed_sram_layout import copy_from, copy_to, layout_view, release_view
from tests.st.wse.host_build_graph.scene_helpers import (
    DEFAULT_CORES,
    DEFAULT_PES_PER_CORE,
    DEFAULT_TOTAL_PES,
    build_callable,
)
from tests.st.wse.host_build_graph.tile_operations.test_execution import load_gate

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]
HERE = Path(__file__).parent
PRODUCERS, CONSUMERS, ROUNDS = 2, 2, 3


@lru_cache
def build_counter(platform):
    return build_callable(
        platform,
        HERE / "kernels",
        "orchestration.cpp",
        [D.INOUT] * 3 + [D.IN] * 6,
        [(f"{name}.cpp", [D.INOUT] * 3 + [D.IN] * 5) for name in ("producer_consumer", "producer", "consumer")],
    )


def prepare(worker, base, split, gated=False, *, owners=None):
    tensors = prepare_values(base)
    args, buffers = TaskArgs(), []
    for index, tensor in enumerate(tensors):
        core = owners[index - 1] if index and owners is not None else index
        buffer = layout_view(worker, tensor.nbytes, core=core)
        copy_to(worker, buffer, tensor)
        buffers.append(buffer)
        view = buffer.tensor(
            shapes=(3,) if index == 0 else tuple(tensor.shape),
            dtype=DataType.UINT64,
            byte_offset=16 if index == 0 else 0,
        )
        args.add_tensor(view, TensorArgType.INOUT)
    base_bits = base if base < (1 << 63) else base - (1 << 64)
    for value in (PRODUCERS, CONSUMERS, ROUNDS, base_bits, int(gated), int(split)):
        args.add_scalar(value)
    return args, buffers, tensors


def check(worker, buffers, tensors, base, cores, path, split, *, placements=None):
    for buffer, tensor in zip(buffers, tensors, strict=True):
        copy_from(worker, tensor, buffer)
    assert tensors[0].tolist() == [991, 992, base + ROUNDS * PRODUCERS, ROUNDS * CONSUMERS, CONSUMERS, 993]
    if placements is None:
        placements = [[0, 0], [0, 1], [1, 0], [1, 1]]
    producer_rows = [pe for _, pe in placements[:PRODUCERS]]
    consumer_rows = [DEFAULT_PES_PER_CORE + pe for _, pe in placements[PRODUCERS:]]
    assert tensors[1].tolist() == [
        base + ROUNDS * 100 + pe if pe in producer_rows else 0 for pe in range(DEFAULT_PES_PER_CORE)
    ]
    (path / "counter-results.json").write_text(
        json.dumps(
            {
                "base": base,
                "cores": cores,
                "split": split,
                "counter": tensors[0].tolist(),
                "payload": tensors[1].tolist(),
                "records": tensors[2].tolist(),
            },
            indent=2,
        )
    )
    rows = tensors[2].tolist()
    for g in range(1, ROUNDS + 1):
        for row_index, placement in zip(producer_rows + consumer_rows, placements, strict=True):
            row = rows[row_index][g - 1]
            assert row[:2] == placement
            assert row[4] == row[3] + 1
            if row_index in producer_rows:
                assert row[5] == base + g * 100 + placement[1]
            else:
                assert row[5] == sum(base + g * 100 + pe for pe in producer_rows)
        assert sorted(rows[p][g - 1][4] for p in producer_rows) == list(
            range(base + (g - 1) * PRODUCERS + 1, base + g * PRODUCERS + 1)
        )
        assert sorted(rows[c][g - 1][4] for c in consumer_rows) == list(
            range((g - 1) * CONSUMERS + 1, g * CONSUMERS + 1)
        )
    assert all(rows[c][0][2] == 1 for c in consumer_rows)
    for index in set(range(2 * DEFAULT_PES_PER_CORE)) - set(producer_rows + consumer_rows):
        assert rows[index] == [[99999] * 6 for _ in range(ROUNDS)]
    events = [json.loads(line) for line in (path / "wse_events.jsonl").read_text().splitlines()]
    for kind in (16, 17):
        pe_events = [e for e in events[1:] if e["kind"] == kind]
        assert all(e["value"] == e["pe"] for e in pe_events)
        assert sorted((e["core"], e["pe"]) for e in pe_events) == sorted(map(tuple, placements))
    completed = [e for e in events[1:] if e["kind"] == 6]
    assert len(completed) == events[0]["expected_tasks"] == (4 if split else 3)
    assert sorted(e["value"] for e in completed) == list(range(1, len(completed) + 1))
    starts = [(e["task"], e["block"]) for e in events[1:] if e["kind"] == 4]
    ends = [(e["task"], e["block"]) for e in events[1:] if e["kind"] == 5]
    assert sorted(starts) == sorted(ends) and len(starts) == len(set(starts))
    assert (path / "deps.json").is_file()
    return events[0]["pe_start_ns"]


def config_for(path):
    config = CallConfig()
    config.output_prefix = str(path)
    config.enable_dep_gen = True
    return config


@pytest.mark.manual(["wsesim"])
@pytest.mark.parametrize("split", [False, True])
def test_counter_graph_rebind_and_reuse(tmp_path, st_platform, split):
    worker = Worker(
        WorkerSpec(2, device_id=0),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        worker.init()
        handle = worker.register(build_counter(st_platform))
        starts_ns = []
        for repeat, base in enumerate((0, 17)):
            args, buffers, tensors = prepare(worker, base, split)
            for reuse in range(2):
                if reuse:
                    for buffer, tensor in zip(buffers, prepare_values(base), strict=True):
                        copy_to(worker, buffer, tensor)
                path = tmp_path / f"{repeat}-{reuse}"
                worker.run(handle, args, config_for(path))
                starts_ns.append(check(worker, buffers, tensors, base, DEFAULT_CORES, path, split))
            for buffer in buffers:
                release_view(worker, buffer)
            # Clearing the case's placement cursors leaves the Worker's SRAM windows alive.
            counter_address = buffers[0].address
            assert counter_address.identity == worker.device_memory().get_base_addr(coreid=0).identity
            persisted = torch.empty_like(tensors[0])
            worker.copy_from(persisted, counter_address)
            torch.testing.assert_close(persisted, tensors[0])
        assert starts_ns[0] > 0 and starts_ns == sorted(starts_ns)
        worker.unregister(handle)
    finally:
        worker.close()
    with pytest.raises((ValueError, RuntimeError)):
        worker.copy_from(persisted, counter_address)


def prepare_values(base):
    return [
        torch.tensor([991, 992, base, 0, 0, 993], dtype=torch.uint64),
        torch.zeros(DEFAULT_PES_PER_CORE, dtype=torch.uint64),
        torch.full((2 * DEFAULT_PES_PER_CORE, ROUNDS, 6), 99999, dtype=torch.uint64),
    ]


@pytest.mark.manual(["wsesim"])
def test_counter_wait_timeout_and_close(tmp_path, st_platform):
    gate = load_gate(tmp_path, "wse_counter_probe", 0b110)
    worker = Worker(
        WorkerSpec(2, device_id=0),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        worker.init()
        handle = worker.register(build_counter(st_platform))
        args, buffers, tensors = prepare(worker, 29, True, gated=True)
        path = tmp_path / "run"
        run = worker.submit(handle, args, config_for(path))
        assert gate.wait_probe(), "producer and consumers must be simultaneously active"
        with pytest.raises(TimeoutError):
            run.wait(timeout=0.01)
        gate.release_probe()
        run.wait()
        check(worker, buffers, tensors, 29, DEFAULT_CORES, path, True)
        args2, _, _ = prepare(worker, 41, False)
        worker.submit(handle, args2, config_for(tmp_path / "close"))
        worker.close()
        closed = [json.loads(line) for line in (tmp_path / "close/wse_events.jsonl").read_text().splitlines()][1:]
        assert len([e for e in closed if e["kind"] == 9]) == 1
        assert len([e for e in closed if e["kind"] == 8]) == DEFAULT_CORES
        assert len([e for e in closed if e["kind"] == 7]) == DEFAULT_TOTAL_PES
    finally:
        gate.release_probe()
        worker.close()


def test_counter_pending_runs_and_device_isolation(tmp_path, st_platform):
    for device in (0, 1):
        worker = Worker(
            WorkerSpec(2, device_id=device),
            platform=st_platform,
            runtime="host_build_graph",
        )
        try:
            worker.init()
            handle = worker.register(build_counter(st_platform))
            pending = []
            for index in range(2):
                base = 50 * device + index * 7
                args, buffers, tensors = prepare(worker, base, True)
                path = tmp_path / f"{device}-{index}"
                pending.append(
                    (
                        worker.submit(handle, args, config_for(path)),
                        buffers,
                        tensors,
                        base,
                        path,
                    )
                )
            for run, buffers, tensors, base, path in reversed(pending):
                run.wait()
                check(worker, buffers, tensors, base, DEFAULT_CORES, path, True)
                for buffer in buffers:
                    release_view(worker, buffer)
            worker.unregister(handle)
        finally:
            worker.close()


@pytest.mark.manual(["wsesim"])
def test_counter_rejects_round_target_overflow(tmp_path, st_platform):
    worker = Worker(
        WorkerSpec(2, device_id=0),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        worker.init()
        handle = worker.register(build_counter(st_platform))
        base = (1 << 64) - 2
        args, buffers, tensors = prepare(worker, base, False)
        worker.run(handle, args, config_for(tmp_path))
        for buffer, tensor in zip(buffers, tensors, strict=True):
            copy_from(worker, tensor, buffer)
        assert tensors[0].tolist() == [991, 992, base, 0, 0, 993]
        assert tensors[1].tolist() == [0] * DEFAULT_PES_PER_CORE
        assert [row[0][0] for row in tensors[2].tolist()] == [(1 << 64) - 4, (1 << 64) - 4, 99999, 99999] * 2
        for buffer in buffers:
            release_view(worker, buffer)
        worker.unregister(handle)
    finally:
        worker.close()
