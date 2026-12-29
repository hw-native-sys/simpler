#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Graph Calendar PGO and Config validation through chip runs."""

from __future__ import annotations

import ctypes
import logging
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import (
    CallConfig,
    DataType,
    GroupTaskArgs,
    TaskArgs,
    TensorArgType,
    _bind_host_log_session_directory,
    _flush_host_log,
)
from simpler.worker import RunReclamationUnconfirmed, Worker

from simpler_setup.scene_test import compile_chip_callable_spec

pytestmark = [
    pytest.mark.platforms(["a5", "a5sim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]

_EVENT = re.compile(r"A5 calendar: (MISS|REUSE|HIT|STORE) [^\n]*kind=(graph_bucket|outer) key=([0-9a-f]{16})\b")
_CORE_STRIDE = 16
_OUT_ELEMENTS = 32 * _CORE_STRIDE
_PRIMARY_GRAPH = 1
_OTHER_GRAPH = 2
_RETRY_MARKER = "retry graph after failed image publication"


@dataclass(frozen=True)
class _Invocation:
    mark: int
    bucket: int = 0
    graph: int = _PRIMARY_GRAPH


def _build_callable(platform, entry="aicpu_orchestration_entry"):
    test_dir = Path(__file__).resolve().parent
    hbg = test_dir.parents[1] / "host_build_graph"
    spec = {
        "orchestration": {
            "source": str(test_dir / "kernels/orchestration/graph_calendar_cache.cpp"),
            "function_name": entry,
            "signature": [D.INOUT, D.INOUT, *([D.IN] * 7)],
        },
        "incores": [
            {
                "func_id": 0,
                "source": str(hbg / "spmd_multiblock_aic/kernels/aic/kernel_stamp_block.cpp"),
                "core_type": "aic",
                "signature": [D.INOUT],
            },
            {
                "func_id": 1,
                "source": str(hbg / "spmd_mixed_waves/kernels/aiv/kernel_mark_aiv.cpp"),
                "core_type": "aiv",
                "signature": [D.INOUT],
            },
        ],
    }
    if entry in (
        "aicpu_orchestration_entry_heap_layout",
        "aicpu_orchestration_entry_resource",
        "aicpu_orchestration_entry_boundary_resources",
    ):
        spec["incores"].append(
            {
                "func_id": 2,
                "source": str(hbg / "spmd_multiblock_aic/kernels/aic/kernel_stamp_block.cpp"),
                "core_type": "aic",
                "signature": [D.OUT],
            }
        )
    return compile_chip_callable_spec(spec, platform, "host_build_graph", (__file__, platform, entry))


def _expected_output(blocks, invocation):
    expected = torch.full((_OUT_ELEMENTS,), -1.0, dtype=torch.float32)
    if invocation is not None:
        expected[: blocks * _CORE_STRIDE : _CORE_STRIDE] = torch.arange(blocks, dtype=expected.dtype)
        expected[1 : blocks * _CORE_STRIDE : _CORE_STRIDE] = blocks
        expected[(4 * invocation.mark + 1) * _CORE_STRIDE] = invocation.mark
    return expected


def _graph_args(buffers, shape, blocks, invocation, prefix=None):
    args = TaskArgs()
    for buffer in buffers:
        args.add_tensor(buffer.tensor(shape, DataType.FLOAT32), TensorArgType.INOUT)
    _add_controls(args, blocks, invocation, prefix)
    return args


def _add_controls(args, blocks, invocation, prefix):
    args.add_scalar(blocks)
    for item in (invocation, prefix):
        args.add_scalar(item.graph if item else 0)
        args.add_scalar(item.mark if item else 0)
        args.add_scalar(ctypes.c_uint64(item.bucket if item else 0))


def _run(
    worker,
    handle,
    buffers,
    invocation,
    *,
    blocks=2,
    prefix=None,
    shape_blocks=False,
    tensor_elements=None,
    config=None,
    outer_blocks=None,
):
    sentinel = torch.full((_OUT_ELEMENTS,), -1.0, dtype=torch.float32)
    shape = (blocks * 64,) if shape_blocks else sentinel.shape
    if tensor_elements is not None:
        shape = (tensor_elements,)
    for buffer in buffers:
        worker.copy_to(buffer, sentinel)
    widths = (blocks, blocks if outer_blocks is None else outer_blocks)
    args = _graph_args(buffers, shape, 0 if shape_blocks else widths[1], invocation, prefix)
    worker.run(handle, args, config=config)
    assert worker.scheduler_runtime_mode == 5
    for buffer, item, width in zip(buffers, (invocation, prefix), widths):
        result = torch.empty_like(sentinel)
        worker.copy_from(result, buffer)
        torch.testing.assert_close(result, _expected_output(width, item), atol=0, rtol=0)


def _await_stores(read_more, mode="default", *, required=()):
    """A completed run can still have unpublished cache entries."""
    deadline = time.monotonic() + 10
    log = read_more()
    if mode == "disabled":
        return log
    while True:
        events = _EVENT.findall(log)
        misses = {
            (kind, key)
            for action, kind, key in events
            if action == "MISS" and (mode == "default" or kind == "graph_bucket")
        }
        pending = misses - {(kind, key) for action, kind, key in events if action == "STORE"}
        missing = set(required) - {kind for kind, _ in misses}
        if not pending and not missing:
            return log
        if time.monotonic() >= deadline:
            pytest.fail(f"Missing calendar MISS for {missing}, STORE for {pending}\n{log}")
        time.sleep(0.01)
        log += read_more()


@pytest.fixture
def calendar_log(capfd, drain_host_log):
    def read(mode="default"):
        return _await_stores(lambda: drain_host_log(capfd), mode)

    return read


def _expect_events(log, kind, *actions):
    observed = [event for event in _EVENT.findall(log) if (event[1] == "outer") == (kind == "outer")]
    assert [(action, observed_kind) for action, observed_kind, _ in observed] == [
        (action, kind) for action in actions
    ], log
    return tuple(key for _, _, key in observed)


def _expect_static_calendar(log):
    assert "A5 calendar: ranges=" in log
    assert re.search(r"A5 calendar: (MISS|REUSE|HIT|STORE)\b", log) is None, log


@contextmanager
def _calendar_worker(platform, device_id, **options):
    worker = Worker(WorkerSpec(2, device_id=device_id), platform=platform, runtime="host_build_graph", **options)
    buffers = []
    try:
        worker.init()
        memory = worker.device_memory()
        for _ in range(3):
            buffers.append(memory.malloc(_OUT_ELEMENTS * 4))
        yield worker, buffers
    finally:
        try:
            for buffer in buffers:
                memory.free(buffer)
        finally:
            worker.close()


@pytest.fixture
def calendar_worker(st_platform, st_device_ids, caplog):
    caplog.set_level(logging.INFO, logger="simpler")
    with _calendar_worker(st_platform, st_device_ids[0]) as resources:
        yield resources


def test_graph_calendar_reuses_plan_across_runs(calendar_worker, st_platform, calendar_log):
    worker, (out_a, out_b, prefix_out) = calendar_worker
    target = _build_callable(st_platform)
    handle = worker.register(target)
    alternate = worker.register(_build_callable(st_platform, "aicpu_orchestration_entry_alternate"))
    assert handle.digest != alternate.digest

    _run(worker, handle, (out_a, prefix_out), _Invocation(mark=1))
    first, stored = _expect_events(calendar_log(), "graph_bucket", "MISS", "STORE")
    assert first == stored

    _run(worker, handle, (out_b, prefix_out), _Invocation(mark=2))
    assert _expect_events(calendar_log(), "graph_bucket", "HIT") == (stored,)

    _run(worker, handle, (out_b, prefix_out), _Invocation(mark=3, bucket=77))
    other_bucket, stored_bucket = _expect_events(calendar_log(), "graph_bucket", "MISS", "STORE")
    assert other_bucket == stored_bucket != stored

    _run(worker, handle, (out_b, prefix_out), _Invocation(mark=3), blocks=4)
    other_shape, stored_shape = _expect_events(calendar_log(), "graph_bucket", "MISS", "STORE")
    assert other_shape == stored_shape != stored

    _run(worker, handle, (out_a, prefix_out), _Invocation(mark=4), prefix=_Invocation(mark=5, graph=_OTHER_GRAPH))
    other_graph, hit, stored_graph = _expect_events(calendar_log(), "graph_bucket", "MISS", "HIT", "STORE")
    assert other_graph == stored_graph != stored
    assert hit == stored

    _run(worker, handle, (out_b, prefix_out), _Invocation(mark=6), blocks=4)
    assert _expect_events(calendar_log(), "graph_bucket", "HIT") == (stored_shape,)

    _run(worker, alternate, (out_a, prefix_out), _Invocation(mark=4))
    miss, store = _expect_events(calendar_log(), "graph_bucket", "MISS", "STORE")
    assert miss == store

    worker.unregister(handle)
    handle = worker.register(target)
    _run(worker, handle, (out_a, prefix_out), _Invocation(mark=4))
    assert _expect_events(calendar_log(), "graph_bucket", "MISS", "STORE") == (stored, stored)


def test_graph_calendar_accepts_zero_and_max_uint64_buckets(calendar_worker, st_platform, calendar_log):
    worker, (out_a, out_b, prefix_out) = calendar_worker
    handle = worker.register(_build_callable(st_platform))
    max_bucket = (1 << 64) - 1

    _run(worker, handle, (out_a, prefix_out), _Invocation(mark=1, bucket=0))
    zero_miss, zero_stored = _expect_events(calendar_log(), "graph_bucket", "MISS", "STORE")
    assert zero_miss == zero_stored

    _run(worker, handle, (out_b, prefix_out), _Invocation(mark=2, bucket=max_bucket))
    max_miss, max_stored = _expect_events(calendar_log(), "graph_bucket", "MISS", "STORE")
    assert max_miss == max_stored != zero_stored

    _run(worker, handle, (out_a, prefix_out), _Invocation(mark=3, bucket=0))
    assert _expect_events(calendar_log(), "graph_bucket", "HIT") == (zero_stored,)

    _run(worker, handle, (out_b, prefix_out), _Invocation(mark=4, bucket=max_bucket))
    assert _expect_events(calendar_log(), "graph_bucket", "HIT") == (max_stored,)


def test_graph_calendar_runs_without_pgo(st_platform, st_device_ids, caplog, capfd, drain_host_log):
    caplog.set_level(logging.INFO, logger="simpler")
    target = _build_callable(st_platform)
    with _calendar_worker(st_platform, st_device_ids[0], disable_pgo=True) as (worker, (out_a, _, prefix_out)):
        handle = worker.register(target)
        for mark, bucket in enumerate((0, 0, 77, (1 << 64) - 1), start=1):
            _run(worker, handle, (out_a, prefix_out), _Invocation(mark=mark, bucket=bucket))
            _expect_static_calendar(drain_host_log(capfd))
        cfg = CallConfig()
        cfg.calendar_pgo_mode = "disabled"
        _run(worker, handle, (out_a, prefix_out), _Invocation(mark=1), config=cfg)
        _expect_static_calendar(drain_host_log(capfd))


@pytest.mark.parametrize("disable_pgo", [False, True], ids=["pgo-on", "pgo-off"])
def test_outer_calendar_respects_worker_pgo_setting(st_platform, st_device_ids, caplog, calendar_log, disable_pgo):
    caplog.set_level(logging.INFO, logger="simpler")
    target = _build_callable(st_platform, entry="aicpu_orchestration_entry_outer")
    with _calendar_worker(st_platform, st_device_ids[0], disable_pgo=disable_pgo) as (worker, (out, _, prefix_out)):
        handle = worker.register(target)
        invocation = _Invocation(mark=1)
        for actions in (("MISS", "STORE"), ("HIT",)):
            _run(worker, handle, (out, prefix_out), invocation)
            log = calendar_log()
            assert "graph_invocations=0" in log, log
            if disable_pgo:
                _expect_static_calendar(log)
            else:
                _expect_events(log, "outer", *actions)


def test_outer_calendar_respects_callable_pgo_setting(st_platform, st_device_ids, caplog, calendar_log):
    caplog.set_level(logging.DEBUG, logger="simpler")
    target = _build_callable(st_platform, entry="aicpu_orchestration_entry_outer")
    with _calendar_worker(st_platform, st_device_ids[0]) as (worker, (out, _, prefix_out)):
        prefill = worker.register(target, disable_pgo=True)
        decode = worker.register(target)
        assert prefill.hashid != decode.hashid

        log = calendar_log()
        assert len(re.findall(r"Uploaded chip callable(?: \(sim\))?:", log)) == 1, log

        invocation = _Invocation(mark=1)
        _run(worker, prefill, (out, prefix_out), invocation)
        _expect_static_calendar(calendar_log())
        _run(worker, decode, (out, prefix_out), invocation)
        _expect_events(calendar_log(), "outer", "MISS", "STORE")
        cfg = CallConfig()
        cfg.calendar_pgo_mode = "disabled"
        _run(worker, prefill, (out, prefix_out), invocation, config=cfg)
        _expect_static_calendar(calendar_log())
        worker.unregister(prefill)
        _run(worker, decode, (out, prefix_out), invocation)
        _expect_events(calendar_log(), "outer", "HIT")


@pytest.mark.platforms(["a5sim"])
@pytest.mark.parametrize("disable_at", ["worker", "startup", "dynamic"])
def test_graph_calendar_runs_without_pgo_in_l3_worker(st_platform, st_device_ids, caplog, disable_at):
    caplog.set_level(logging.INFO, logger="simpler")
    log_dir = Path(_bind_host_log_session_directory())
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
        disable_pgo=disable_at == "worker",
    )
    try:
        target = _build_callable(st_platform)
        if disable_at != "dynamic":
            handle = worker.register(target, disable_pgo=disable_at == "startup")
        worker.init()
        (pid,) = worker._chip_pids  # noqa: SLF001
        child_log = log_dir / f"host.{pid}.log"
        start = child_log.stat().st_size if child_log.exists() else 0
        if disable_at == "dynamic":
            handle = worker.register(target, disable_pgo=True)
        memory = worker.device_memory(worker_id=0)
        host = worker.create_buffer(_OUT_ELEMENTS * 4)
        buffers = (memory.malloc(host.nbytes), memory.malloc(host.nbytes))
        sentinel = _expected_output(2, None)

        def submit(orch, args, config):
            orch.submit_next_level(handle, args, config, worker=0)

        with host.host_view() as host_view:
            submit_entry = worker.register(submit, kind="orch")
            for mark, bucket in enumerate((0, 0, 77, (1 << 64) - 1), start=1):
                invocation = _Invocation(mark=mark, bucket=bucket)
                ctypes.memmove(host.base, sentinel.data_ptr(), host.nbytes)
                for buffer in buffers:
                    worker.copy_to(buffer, host)
                worker.run(submit_entry, _graph_args(buffers, sentinel.shape, 2, invocation))
                for buffer, item in zip(buffers, (invocation, None)):
                    worker.copy_from(host, buffer)
                    output = torch.frombuffer(bytearray(host_view), dtype=torch.float32)
                    torch.testing.assert_close(output, _expected_output(2, item), atol=0, rtol=0)
    finally:
        worker.close()

    with child_log.open("rb") as stream:
        stream.seek(start)
        log = stream.read().decode()
    assert log.count("A5 calendar: ranges=") == 4, log
    _expect_static_calendar(log)


@pytest.mark.parametrize("disable_at", [None, "worker", "callable"], ids=["pgo-on", "pgo-off", "callable-pgo-off"])
def test_graph_calendar_rejects_structure_change_for_equal_config(
    st_platform, st_device_ids, caplog, calendar_log, monkeypatch, disable_at
):
    monkeypatch.setenv("SIMPLER_HBG_CALENDAR_DFX_ENABLE", "1")
    caplog.set_level(logging.INFO, logger="simpler")
    target = _build_callable(st_platform)
    with _calendar_worker(st_platform, st_device_ids[0], disable_pgo=disable_at == "worker") as (worker, buffers):
        handle = worker.register(target, disable_pgo=disable_at == "callable")
        _check_structure_mismatch(worker, buffers, handle, calendar_log, disable_at is not None)


def _check_structure_mismatch(worker, buffers, handle, read_log, disable_pgo):
    out_a, out_b, prefix_out = buffers
    _run(worker, handle, (out_a, prefix_out), _Invocation(mark=1), blocks=4, shape_blocks=True)
    first = read_log()

    for bucket in (0, 77, (1 << 64) - 1):
        prefix = _Invocation(mark=1, graph=_OTHER_GRAPH) if bucket == 77 else None
        with pytest.raises(RuntimeError, match=r"prepare_native_run failed"):
            _run(
                worker,
                handle,
                (out_b, prefix_out),
                _Invocation(mark=1, bucket=bucket),
                blocks=8,
                prefix=prefix,
                shape_blocks=True,
            )
        log = read_log()
        assert re.search(r"Graph .*task=0 field=block_num expected=4 actual=8", log), log
        assert not _EVENT.search(log), log

    _run(worker, handle, (out_b, prefix_out), _Invocation(mark=1), blocks=8)
    new_config = read_log()
    _run(worker, handle, (out_b, prefix_out), _Invocation(mark=2), blocks=8)
    same_new_config = read_log()
    _run(worker, handle, (out_a, prefix_out), _Invocation(mark=2), blocks=4, shape_blocks=True)
    original_config = read_log()

    if not disable_pgo:
        _, four = _expect_events(first, "graph_bucket", "MISS", "STORE")
        miss, eight = _expect_events(new_config, "graph_bucket", "MISS", "STORE")
        assert miss == eight != four
        assert _expect_events(same_new_config, "graph_bucket", "HIT") == (eight,)
        assert _expect_events(original_config, "graph_bucket", "HIT") == (four,)
    else:
        for log in (first, new_config, same_new_config, original_config):
            _expect_static_calendar(log)


@pytest.mark.parametrize("disable_at", [None, "worker", "callable"])
def test_graph_config_checks_normalized_resources(
    st_platform, st_device_ids, capfd, drain_host_log, monkeypatch, disable_at
):
    monkeypatch.setenv("SIMPLER_HBG_CALENDAR_DFX_ENABLE", "1")
    target = _build_callable(st_platform, entry="aicpu_orchestration_entry_resource")
    with _calendar_worker(st_platform, st_device_ids[0], disable_pgo=disable_at == "worker") as (worker, buffers):
        handle = worker.register(target, disable_pgo=disable_at == "callable")
        _run(worker, handle, buffers[:2], _Invocation(1), tensor_elements=256)
        drain_host_log(capfd)
        # Only the first predecessor changes, including on a never-seen bucket.
        for bucket in (77, 0):
            with pytest.raises(RuntimeError, match="prepare_native_run failed"):
                _run(worker, handle, buffers[:2], _Invocation(1, bucket), tensor_elements=384)
            log = drain_host_log(capfd)
            assert "resource dependencies changed for Graph shell=" in log, log
            assert "task=3 field=resource_predecessor expected=0 actual=1" in log, log
        # [C, A, A] and [A, C] describe the same constraints.
        for elements in (512, 256):
            _run(worker, handle, buffers[:2], _Invocation(1, 77), tensor_elements=elements)


def test_resource_edges_between_repeated_graph_invocations(calendar_worker, st_platform, calendar_log):
    worker, (out_a, out_b, _) = calendar_worker
    handle = worker.register(_build_callable(st_platform, entry="aicpu_orchestration_entry_boundary_resources"))
    for mark in (1, 3):
        _run(worker, handle, (out_a, out_b), _Invocation(mark), prefix=_Invocation(mark + 1))
        log = calendar_log()
        assert "phases=4 graph_invocations=2" in log, log
        if mark == 1:
            _expect_events(log, "outer", "MISS", "STORE")
            reused, miss, stored = _expect_events(log, "graph_bucket", "REUSE", "MISS", "STORE")
            assert reused == miss == stored
        else:
            _expect_events(log, "outer", "HIT")
            assert _expect_events(log, "graph_bucket", "HIT", "HIT") == (stored, stored)


def test_graph_resource_edges_without_pgo(st_platform, st_device_ids, caplog, capfd, drain_host_log):
    caplog.set_level(logging.INFO, logger="simpler")
    target = _build_callable(st_platform, entry="aicpu_orchestration_entry_heap_layout")
    with _calendar_worker(st_platform, st_device_ids[0], disable_pgo=True) as (worker, (out_a, out_b, _)):
        handle = worker.register(target)
        _run(worker, handle, (out_a, out_b), _Invocation(mark=1), tensor_elements=256)
        _expect_static_calendar(drain_host_log(capfd))


def test_graph_calendar_reuses_bucket_across_heap_offsets(calendar_worker, st_platform, calendar_log):
    worker, (out_a, out_b, _) = calendar_worker
    handle = worker.register(_build_callable(st_platform, entry="aicpu_orchestration_entry_heap_layout"))
    args = (worker, handle, (out_a, out_b), _Invocation(mark=1))

    _run(*args, tensor_elements=256)
    miss, original = _expect_events(calendar_log(), "graph_bucket", "MISS", "STORE")
    assert miss == original

    # Swapping which scratch buffer is largest changes the offsets.
    _run(*args, tensor_elements=512)
    assert _expect_events(calendar_log(), "graph_bucket", "HIT") == (original,)

    _run(*args, tensor_elements=448)
    assert _expect_events(calendar_log(), "graph_bucket", "HIT") == (original,)
    _run(*args, tensor_elements=320)
    assert _expect_events(calendar_log(), "graph_bucket", "HIT") == (original,)


def test_graph_calendar_samples_one_invocation_per_bucket(calendar_worker, st_platform, calendar_log):
    worker, (out_a, out_b, prefix_out) = calendar_worker
    handle = worker.register(_build_callable(st_platform))

    _run(worker, handle, (out_a, prefix_out), _Invocation(mark=1), prefix=_Invocation(mark=2))
    reused, miss, stored = _expect_events(calendar_log(), "graph_bucket", "REUSE", "MISS", "STORE")
    assert reused == miss == stored

    _run(worker, handle, (out_b, prefix_out), _Invocation(mark=3, bucket=42), prefix=_Invocation(mark=4))
    hit, miss, stored_other = _expect_events(calendar_log(), "graph_bucket", "HIT", "MISS", "STORE")
    assert hit == stored
    assert miss == stored_other != stored


def _exercise_retry_after_publish_failure(library, device_id, first_mode, layout):
    fault = ctypes.CDLL(library, mode=ctypes.RTLD_GLOBAL)
    fault.arm_calendar_publish_fault.argtypes = []
    fault.arm_calendar_publish_fault.restype = None
    logging.getLogger("simpler").setLevel(logging.INFO)

    with _calendar_worker("a5sim", device_id) as (worker, (out_a, out_b, prefix_out)):
        entry = "aicpu_orchestration_entry_prefill_mixed" if layout == "mixed" else "aicpu_orchestration_entry"
        handle = worker.register(_build_callable("a5sim", entry=entry))
        cfg = CallConfig()
        cfg.calendar_pgo_mode = first_mode

        def run(out, mark):
            prefix = _Invocation(mark=mark + 1, graph=_OTHER_GRAPH) if layout == "mixed" else None
            _run(worker, handle, (out, prefix_out), _Invocation(mark=mark), prefix=prefix, config=cfg)

        fault.arm_calendar_publish_fault()
        with pytest.raises(RuntimeError, match=r"prepare_native_run failed with code -1000\b"):
            run(out_a, 1)
        assert _flush_host_log()
        print(_RETRY_MARKER, file=sys.stderr, flush=True)

        # A missing static entry would trigger training on this retry.
        cfg.calendar_pgo_mode = "default"
        run(out_b, 2)
        run(out_a, 3)
        assert _flush_host_log()


@pytest.mark.platforms(["a5sim"])
@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux ELF symbol interposition")
@pytest.mark.parametrize(
    ("first_mode", "layout"),
    [("default", "graph"), ("disabled", "graph"), ("graph_only", "mixed"), ("disabled", "mixed")],
)
def test_graph_calendar_retries_after_failed_bind(st_device_ids, tmp_path, first_mode, layout):
    test_dir = Path(__file__).resolve().parent
    common_include = test_dir.parents[4] / "src" / "common"
    source = test_dir / "support" / "fail_publish_image.cpp"
    library = tmp_path / "fail_publish_image.so"
    subprocess.run(
        ["c++", "-std=c++17", "-shared", "-fPIC", "-I", str(common_include), str(source), "-o", str(library), "-ldl"],
        check=True,
        timeout=60,
    )
    # The interposer must be loaded before the simulator runtime and stay local to this test process.
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(library), str(st_device_ids[0]), first_mode, layout],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    failed, marker, retried = result.stderr.partition(_RETRY_MARKER)
    assert marker, result.stderr
    assert "publishing this run's image failed" in failed, failed
    # Published outer plans survive image failure. Only the default pure-Graph skeleton logs STORE.
    outer_events = ("MISS", "STORE") if first_mode == "default" else ("MISS",)
    outer_keys = _expect_events(failed, "outer", *outer_events)
    assert _expect_events(retried, "outer", "HIT", "HIT") == (outer_keys[0],) * 2

    # A static Graph plan survives too. An unfinished sample must be discarded and retrained.
    (key,) = _expect_events(failed, "graph_bucket", "MISS")
    graph_events = ("HIT", "HIT") if first_mode == "disabled" else ("MISS", "STORE", "HIT")
    assert _expect_events(retried, "graph_bucket", *graph_events) == (key,) * len(graph_events)


if __name__ == "__main__":
    _exercise_retry_after_publish_failure(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4])


@pytest.mark.parametrize(
    ("first_mode", "outer_miss", "graph_miss"),
    [
        ("default", ("MISS", "STORE"), ("MISS", "STORE")),
        ("graph_only", ("MISS",), ("MISS", "STORE")),
        ("disabled", ("MISS",), ("MISS",)),
    ],
)
def test_all_pgo_modes_share_outer_and_graph_plans(
    calendar_worker, st_platform, calendar_log, first_mode, outer_miss, graph_miss
):
    worker, (out_a, out_b, outer_out) = calendar_worker
    handle = worker.register(_build_callable(st_platform, entry="aicpu_orchestration_entry_prefill_mixed"))

    def run(mode, mark):
        cfg = CallConfig()
        cfg.calendar_pgo_mode = mode
        _run(
            worker,
            handle,
            (out_a if mark % 2 else out_b, outer_out),
            _Invocation(mark=mark, bucket=11),
            prefix=_Invocation(mark=mark + 1, graph=_OTHER_GRAPH),
            config=cfg,
        )
        return calendar_log(mode)

    # The first dispatch decides which scopes train. All later modes reuse both plans.
    cold = run(first_mode, 1)
    outer = _expect_events(cold, "outer", *outer_miss)[0]
    graph = _expect_events(cold, "graph_bucket", *graph_miss)[0]
    for mark, mode in enumerate(("default", "graph_only", "disabled"), start=2):
        log = run(mode, mark)
        assert _expect_events(log, "outer", "HIT") == (outer,)
        assert _expect_events(log, "graph_bucket", "HIT") == (graph,)


def test_all_modes_require_outer_hash_unless_caching_is_disabled(calendar_worker, st_platform, calendar_log):
    worker, (out_a, out_b, prefix_out) = calendar_worker
    target = _build_callable(st_platform, entry="aicpu_orchestration_entry_outer")
    pgo_handle = worker.register(target)
    opt_out_handle = worker.register(target, disable_pgo=True)

    for bucket, out in ((0, out_a), ((1 << 64) - 1, out_b)):
        _run(worker, pgo_handle, (out, prefix_out), _Invocation(mark=3, bucket=bucket))
        assert _expect_events(calendar_log(), "outer", "MISS", "STORE") == (f"{bucket:016x}",) * 2

    missing = _Invocation(mark=1, graph=0)
    for mode in ("default", "graph_only", "disabled"):
        cfg = CallConfig()
        cfg.calendar_pgo_mode = mode
        with pytest.raises(RuntimeError, match=r"prepare_native_run failed"):
            _run(worker, pgo_handle, (out_a, prefix_out), missing, config=cfg)
        log = calendar_log()
        assert "rt_set_outer_calendar_hash must be called" in log and not _EVENT.search(log), log
        _run(worker, opt_out_handle, (out_a, prefix_out), missing, config=cfg)
        _expect_static_calendar(calendar_log())

    _run(worker, pgo_handle, (out_b, prefix_out), _Invocation(mark=2))
    assert _expect_events(calendar_log(), "outer", "HIT") == ("0" * 16,)


@pytest.mark.parametrize("entry,reason", [("duplicate", "more than once"), ("nested", "inside a Graph")])
def test_invalid_outer_hash_declaration_fails_bind(calendar_worker, st_platform, capfd, drain_host_log, entry, reason):
    worker, (out, _, prefix_out) = calendar_worker
    handle = worker.register(_build_callable(st_platform, entry=f"aicpu_orchestration_entry_{entry}"))
    with pytest.raises(RuntimeError, match=r"prepare_native_run failed"):
        _run(worker, handle, (out, prefix_out), _Invocation(mark=1))
    log = drain_host_log(capfd)
    assert f"rt_set_outer_calendar_hash called {reason}" in log and not _EVENT.search(log), log


@pytest.mark.parametrize("mode", ["default", "graph_only", "disabled"])
def test_two_level_outer_and_graph_calendars_hit_independently_across_dynamic_args(
    calendar_worker, st_platform, calendar_log, mode
):
    worker, (out_a, out_b, outer_out) = calendar_worker
    handle = worker.register(_build_callable(st_platform, entry="aicpu_orchestration_entry_prefill_mixed"))
    outer_a, outer_b = 2, 3
    sub_a, sub_b = 11, 22

    cfg = CallConfig()
    cfg.calendar_pgo_mode = mode
    outer_miss = ("MISS", "STORE") if mode == "default" else ("MISS",)
    graph_miss = ("MISS",) if mode == "disabled" else ("MISS", "STORE")
    hit = ("HIT",)
    sub_keys = {}
    for out, mark, prefix_mark, outer, sub, outer_events, sub_events in (
        (out_a, 1, 2, outer_a, sub_a, outer_miss, graph_miss),
        (out_b, 3, 4, outer_a, sub_b, hit, graph_miss),
        (out_a, 5, 6, outer_b, sub_b, outer_miss, hit),
        (out_b, 6, 7, outer_a, sub_a, hit, hit),
        (out_a, 7, 1, outer_a, sub_b, hit, hit),
    ):
        _run(
            worker,
            handle,
            (out, outer_out),
            _Invocation(mark=mark, bucket=sub),
            prefix=_Invocation(mark=prefix_mark, graph=_OTHER_GRAPH),
            outer_blocks=outer,
            config=cfg,
        )
        log = calendar_log(mode)
        assert _expect_events(log, "outer", *outer_events) == (f"{outer:016x}",) * len(outer_events)
        keys = _expect_events(log, "graph_bucket", *sub_events)
        if sub_events == graph_miss:
            assert len(set(keys)) == 1 and keys[0] not in sub_keys.values()
            sub_keys[sub] = keys[0]
        else:
            assert keys == (sub_keys[sub],)


@pytest.mark.parametrize("first_mode", ["default", "disabled"])
def test_calendar_dfx_validates_outer_structure_and_rejects_cross_mode_hit(
    st_platform, st_device_ids, caplog, calendar_log, monkeypatch, first_mode
):
    caplog.set_level(logging.INFO, logger="simpler")
    monkeypatch.delenv("SIMPLER_HBG_CALENDAR_DFX_ENABLE", raising=False)
    target = _build_callable(st_platform, "aicpu_orchestration_entry_dfx")
    with _calendar_worker(st_platform, st_device_ids[0]) as (worker, (out_a, out_b, prefix_out)):
        handle = worker.register(target)
        # Populate the outer bucket while DFX is disabled.
        cfg = CallConfig()
        cfg.calendar_pgo_mode = first_mode
        _run(worker, handle, (out_a, prefix_out), _Invocation(mark=1, bucket=11, graph=301), config=cfg)
        calendar_log(first_mode)

        # Turning on DFX rejects hits on entries without a reference.
        monkeypatch.setenv("SIMPLER_HBG_CALENDAR_DFX_ENABLE", "1")
        with pytest.raises(RuntimeError, match=r"prepare_native_run failed"):
            _run(worker, handle, (out_a, prefix_out), _Invocation(mark=2, bucket=11, graph=301))
        cross_log = calendar_log()
        assert "without DFX reference structure" in cross_log, cross_log

        # Both static and trained entries must retain their references across mode and bucket changes.
        _run(worker, handle, (out_a, prefix_out), _Invocation(mark=1, bucket=21, graph=302), config=cfg)
        calendar_log(first_mode)
        _run(worker, handle, (out_b, prefix_out), _Invocation(mark=2, bucket=21, graph=302))
        log = calendar_log()
        _expect_events(log, "outer", "HIT")
        _expect_events(log, "graph_bucket", "HIT")
        _run(worker, handle, (out_b, prefix_out), _Invocation(mark=2, bucket=22, graph=302))
        calendar_log()

        with pytest.raises(RuntimeError, match=r"prepare_native_run failed"):
            _run(
                worker,
                handle,
                (out_a, prefix_out),
                _Invocation(mark=3, bucket=21, graph=302),
                prefix=_Invocation(mark=4, graph=_OTHER_GRAPH, bucket=23),
            )
        mismatch_log = calendar_log()
        assert "scope=outer outer_calendar_hash=000000000000012e structure mismatch" in mismatch_log, mismatch_log


def _group_args(buffers, shape, widths, invocation, use_template):
    if not use_template:
        return [_graph_args(pair, shape, blocks, invocation) for pair, blocks in zip(buffers, widths)]
    template = GroupTaskArgs()
    for tensors in zip(*buffers):
        template.add_tensor([buf.tensor(shape, DataType.FLOAT32) for buf in tensors], TensorArgType.INOUT)
    _add_controls(template, list(widths), invocation, None)
    return template


def _wait_for_rank_stores(path, offset):
    def read_more():
        nonlocal offset
        if not path.exists():
            return ""
        with path.open("rb") as stream:
            stream.seek(offset)
            chunk = stream.read()
            offset = stream.tell()
        return chunk.decode(errors="replace")

    # A child's writer may still be publishing the MISS records when the parent resumes.
    _await_stores(read_more, required=("outer", "graph_bucket"))
    return offset


@pytest.mark.device_count(2)
@pytest.mark.parametrize("mode", ["default", "disabled"])
@pytest.mark.parametrize("use_template", [False, True], ids=["list", "template"])
def test_local_group_plans_calendars_independently(st_platform, st_device_ids, caplog, mode, use_template):
    caplog.set_level(logging.INFO, logger="simpler")
    log_dir = Path(_bind_host_log_session_directory())
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    workers = [1, 0]
    try:
        handle = worker.register(_build_callable(st_platform, "aicpu_orchestration_entry_group"))
        worker.init()
        logs = [log_dir / f"host.{worker._chip_pids[i]}.log" for i in workers]  # noqa: SLF001
        offsets = [file.stat().st_size if file.exists() else 0 for file in logs]
        cursors = offsets.copy()
        trained = [set() for _ in workers]
        host = worker.create_buffer(_OUT_ELEMENTS * 4)
        buffers = [[worker.device_memory(worker_id=i).malloc(host.nbytes) for _ in range(2)] for i in workers]
        sentinel = _expected_output(2, None)
        cfg = CallConfig()
        cfg.calendar_pgo_mode = mode

        def submit(orch, _args, _config):
            if warmup:
                orch.submit_next_level(handle, frames, cfg, worker=workers[0])
            else:
                orch.submit_next_level_group(handle, frames, cfg, workers=workers)

        with host.host_view() as view:
            submit_entry = worker.register(submit, kind="orch")
            for mark, widths in enumerate(((2, 3), (2, 3), (2, 4), (2, 3), (2, 3)), start=1):
                warmup = mark == 1
                invocation = _Invocation(mark=mark)
                frames = (
                    _graph_args(buffers[0], sentinel.shape, widths[0], invocation)
                    if warmup
                    else _group_args(buffers, sentinel.shape, widths, invocation, use_template)
                )
                ctypes.memmove(host.base, sentinel.data_ptr(), host.nbytes)
                for pair in buffers:
                    for buf in pair:
                        worker.copy_to(buf, host)
                completions = []
                worker.submit(submit_entry, completion_callback=completions.append).wait(timeout=30)
                assert completions == [None]
                for rank, pair in enumerate(buffers):
                    expected = sentinel if warmup and rank == 1 else _expected_output(widths[rank], invocation)
                    for buf in pair:
                        worker.copy_from(host, buf)
                        actual = torch.frombuffer(bytearray(view), dtype=torch.float32)
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    if mode == "default" and (not warmup or rank == 0) and widths[rank] not in trained[rank]:
                        cursors[rank] = _wait_for_rank_stores(logs[rank], cursors[rank])
                        trained[rank].add(widths[rank])
    finally:
        worker.close()

    cold = ["MISS", "STORE"] if mode == "default" else ["MISS"]
    for rank, (path, offset) in enumerate(zip(logs, offsets)):
        log = path.read_bytes()[offset:].decode()
        assert log.count("A5 calendar: ranges=") == (5 if rank == 0 else 4), log
        # Rank 0 reuses its warmup plan. Rank 1 changes width then returns to its first plan.
        actions = [*cold, *(["HIT"] * 4)] if rank == 0 else [*cold, *cold, "HIT", "HIT"]
        outer = _expect_events(log, "outer", *actions)
        widths = [2] * len(actions) if rank == 0 else [3] * len(cold) + [4] * len(cold) + [3, 3]
        assert outer == tuple(f"{width:016x}" for width in widths)
        graph = _expect_events(log, "graph_bucket", *actions)
        assert len(set(graph)) == rank + 1 and graph[-1] == graph[-2] == graph[0]


@pytest.mark.platforms(["a5sim"])
@pytest.mark.device_count(2)
def test_group_with_missing_outer_hash_reports_one_failure_and_recovers(st_platform, st_device_ids):
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        handle = worker.register(_build_callable(st_platform, "aicpu_orchestration_entry_outer"))
        worker.init()
        host = worker.create_buffer(_OUT_ELEMENTS * 4)
        buffers = [[worker.device_memory(worker_id=i).malloc(host.nbytes) for _ in range(2)] for i in (1, 0)]
        sentinel = _expected_output(2, None)

        def make_frames(invocations):
            ctypes.memmove(host.base, sentinel.data_ptr(), host.nbytes)
            for pair in buffers:
                for buf in pair:
                    worker.copy_to(buf, host)
            return [_graph_args(pair, sentinel.shape, 2, invocation) for pair, invocation in zip(buffers, invocations)]

        def check_outputs(invocations):
            with host.host_view() as view:
                for pair, invocation in zip(buffers, invocations):
                    # The outer entry only writes the first tensor on each rank.
                    for buf, expected in zip(pair, (_expected_output(2, invocation), sentinel)):
                        worker.copy_from(host, buf)
                        actual = torch.frombuffer(bytearray(view), dtype=torch.float32)
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

        def submit(orch, _args, config):
            orch.submit_next_level_group(handle, frames, config, workers=[1, 0])

        submit_entry = worker.register(submit, kind="orch")
        frames = make_frames((_Invocation(mark=1), _Invocation(mark=2, graph=0)))
        completions = []
        with pytest.raises(RuntimeError, match="prepare_native_run failed"):
            worker.submit(submit_entry, completion_callback=completions.append).wait(timeout=30)
        assert len(completions) == 1 and completions[0] is not None
        assert not isinstance(completions[0], RunReclamationUnconfirmed)

        retry = (_Invocation(mark=3), _Invocation(mark=4))
        frames = make_frames(retry)
        worker.submit(submit_entry, completion_callback=completions.append).wait(timeout=30)
        assert len(completions) == 2 and completions[1] is None
        check_outputs(retry)
    finally:
        worker.close()
