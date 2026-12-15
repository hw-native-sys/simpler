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
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import (
    CallConfig,
    DataType,
    TaskArgs,
    TensorArgType,
    _bind_host_log_session_directory,
    _flush_host_log,
)
from simpler.worker import Worker

from simpler_setup.scene_test import compile_chip_callable_spec

pytestmark = [
    pytest.mark.platforms(["a5", "a5sim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]

_EVENT = re.compile(
    r"A5 calendar: (MISS|REUSE|HIT|STORE) [^\n]*kind=(graph_bucket|graph_args|outer) key=([0-9a-f]{16})\b"
)
_ANY_EVENT = _EVENT
_CORE_STRIDE = 16
_OUT_ELEMENTS = 32 * _CORE_STRIDE
_PRIMARY_GRAPH = 1
_OTHER_GRAPH = 2
_RETRY_MARKER = "retry graph after failed image publication"


@dataclass(frozen=True)
class _Invocation:
    mark: int
    bucket: int | None = 0
    graph: int = _PRIMARY_GRAPH


def _build_callable(platform, entry="aicpu_orchestration_entry", *, static_calendar=False):
    test_dir = Path(__file__).resolve().parent
    hbg = test_dir.parents[1] / "host_build_graph"
    source = "static_calendar.cpp" if static_calendar else "graph_calendar_cache.cpp"
    spec = {
        "orchestration": {
            "source": str(test_dir / "kernels/orchestration" / source),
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
    if entry == "aicpu_orchestration_entry_heap_layout":
        spec["incores"].append(
            {
                "func_id": 2,
                "source": str(hbg / "spmd_multiblock_aic/kernels/aic/kernel_stamp_block.cpp"),
                "core_type": "aic",
                "signature": [D.OUT],
            }
        )
    return compile_chip_callable_spec(spec, platform, "host_build_graph", (__file__, platform, entry, static_calendar))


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
    args.add_scalar(blocks)
    for item in (invocation, prefix):
        args.add_scalar(item.graph if item else 0)
        args.add_scalar(item.mark if item else 0)
        args.add_scalar(item.bucket if item and item.bucket is not None else -1)
    return args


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
):
    sentinel = torch.full((_OUT_ELEMENTS,), -1.0, dtype=torch.float32)
    shape = (blocks * 64,) if shape_blocks else sentinel.shape
    if tensor_elements is not None:
        shape = (tensor_elements,)
    for buffer in buffers:
        worker.copy_to(buffer, sentinel)
    args = _graph_args(buffers, shape, 0 if shape_blocks else blocks, invocation, prefix)
    worker.run(handle, args, config=config)
    assert worker.scheduler_runtime_mode == 5
    for buffer, item in zip(buffers, (invocation, prefix)):
        result = torch.empty_like(sentinel)
        worker.copy_from(result, buffer)
        torch.testing.assert_close(result, _expected_output(blocks, item), atol=0, rtol=0)


def _expect_events(log, kind, *actions):
    observed = [event for event in _EVENT.findall(log) if (event[1] == "outer") == (kind == "outer")]
    assert [(action, observed_kind) for action, observed_kind, _ in observed] == [
        (action, kind) for action in actions
    ], log
    return tuple(key for _, _, key in observed)


def _expect_static_calendar(log):
    assert "A5 calendar: ranges=" in log
    assert re.search(r"A5 calendar: (MISS|REUSE|HIT|STORE|COHORT_SAMPLE)\b", log) is None, log


@contextmanager
def _calendar_worker(platform, device_id, **options):
    worker = Worker(level=2, platform=platform, runtime="host_build_graph", device_id=device_id, **options)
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


def test_static_calendar_reuses_only_identical_bindings(calendar_worker, st_platform, capfd, drain_host_log):
    worker, (out_a, out_b, prefix_out) = calendar_worker
    handle = worker.register(_build_callable(st_platform, static_calendar=True))
    cases = (
        (out_a, _Invocation(mark=1), _OUT_ELEMENTS, False),
        (out_a, _Invocation(mark=1), _OUT_ELEMENTS, True),
        (out_b, _Invocation(mark=1), _OUT_ELEMENTS, False),
        (out_b, _Invocation(mark=2), _OUT_ELEMENTS, False),
        (out_b, _Invocation(mark=2), _OUT_ELEMENTS // 2, False),
        (out_b, _Invocation(mark=2), _OUT_ELEMENTS // 2, True),
    )
    for out, invocation, elements, reuse in cases:
        _run(worker, handle, (out, prefix_out), invocation, tensor_elements=elements)
        log = drain_host_log(capfd)
        assert ("host-orch: heap_plan" not in log) == reuse, log


def test_graph_calendar_reuses_plan_across_runs(calendar_worker, st_platform, capfd, drain_host_log):
    worker, (out_a, out_b, prefix_out) = calendar_worker
    target = _build_callable(st_platform)
    handle = worker.register(target)
    alternate = worker.register(_build_callable(st_platform, "aicpu_orchestration_entry_alternate"))
    assert handle.digest != alternate.digest

    _run(worker, handle, (out_a, prefix_out), _Invocation(mark=1))
    first, stored = _expect_events(drain_host_log(capfd), "graph_bucket", "MISS", "STORE")
    assert first == stored

    _run(worker, handle, (out_b, prefix_out), _Invocation(mark=2))
    assert _expect_events(drain_host_log(capfd), "graph_bucket", "HIT") == (stored,)

    _run(worker, handle, (out_b, prefix_out), _Invocation(mark=3, bucket=77))
    other_bucket, stored_bucket = _expect_events(drain_host_log(capfd), "graph_bucket", "MISS", "STORE")
    assert other_bucket == stored_bucket != stored

    _run(worker, handle, (out_b, prefix_out), _Invocation(mark=3), blocks=4)
    other_shape, stored_shape = _expect_events(drain_host_log(capfd), "graph_bucket", "MISS", "STORE")
    assert other_shape == stored_shape != stored

    _run(worker, handle, (out_a, prefix_out), _Invocation(mark=4), prefix=_Invocation(mark=5, graph=_OTHER_GRAPH))
    other_graph, hit, stored_graph = _expect_events(drain_host_log(capfd), "graph_bucket", "MISS", "HIT", "STORE")
    assert other_graph == stored_graph != stored
    assert hit == stored

    _run(worker, handle, (out_b, prefix_out), _Invocation(mark=6), blocks=4)
    assert _expect_events(drain_host_log(capfd), "graph_bucket", "HIT") == (stored_shape,)

    _run(worker, alternate, (out_a, prefix_out), _Invocation(mark=4))
    miss, store = _expect_events(drain_host_log(capfd), "graph_bucket", "MISS", "STORE")
    assert miss == store

    worker.unregister(handle)
    handle = worker.register(target)
    _run(worker, handle, (out_a, prefix_out), _Invocation(mark=4))
    assert _expect_events(drain_host_log(capfd), "graph_bucket", "MISS", "STORE") == (stored, stored)


@pytest.mark.parametrize("disable_pgo", [False, True], ids=["pgo-on", "pgo-off"])
def test_static_calendar_reuses_multistep_seed(st_platform, st_device_ids, caplog, capfd, drain_host_log, disable_pgo):
    caplog.set_level(logging.INFO, logger="simpler")
    target = _build_callable(st_platform, "aicpu_orchestration_entry_steps", static_calendar=True)
    with _calendar_worker(st_platform, st_device_ids[0], disable_pgo=disable_pgo) as (worker, (out, other, prefix)):
        handle = worker.register(target)
        for buffer, steps in ((out, 8), (out, 64), (other, 64)):
            invocation = _Invocation(mark=1, bucket=steps)
            _run(worker, handle, (buffer, prefix), invocation)
            cold = drain_host_log(capfd)
            assert "reusing static Calendar seed" not in cold, cold
            assert "reusing static range image" not in cold, cold

            _run(worker, handle, (buffer, prefix), invocation)
            warm = drain_host_log(capfd)
            assert "reusing static Calendar seed" in warm, warm
            assert "reusing static range image" in warm, warm


def test_bound_calendar_invalidates_changed_bindings(st_platform, st_device_ids, caplog):
    caplog.set_level(logging.INFO, logger="simpler")
    target = _build_callable(st_platform, "aicpu_orchestration_entry_steps", static_calendar=True)
    log_dir = Path(_bind_host_log_session_directory())
    worker = Worker(
        level=3,
        platform=st_platform,
        runtime="host_build_graph",
        device_ids=st_device_ids,
        pipeline_depth=1,
        disable_pgo=True,
    )
    try:
        handle = worker.register(target)
        worker.init()
        (pid,) = worker._chip_pids  # noqa: SLF001
        child_log = log_dir / f"host.{pid}.log"
        memory = worker.device_memory(worker_id=0)
        host = worker.create_buffer(_OUT_ELEMENTS * 4)
        out, other, prefix = (memory.malloc(host.nbytes) for _ in range(3))
        sentinel = _expected_output(2, None)

        def submit(orch, args, config):
            orch.submit_next_level(handle, args, config, worker=0)

        def step(buffer, mark, steps, elements):
            invocation = _Invocation(mark=mark, bucket=steps)
            ctypes.memmove(host.base, sentinel.data_ptr(), host.nbytes)
            worker.copy_to(buffer, host)
            worker.copy_to(prefix, host)
            worker.run(submit, _graph_args((buffer, prefix), (elements,), 2, invocation))
            worker.copy_from(host, buffer)
            with host.host_view() as host_view:
                output = torch.frombuffer(bytearray(host_view), dtype=torch.float32)
            torch.testing.assert_close(output, _expected_output(2, invocation), atol=0, rtol=0)

        cases = (
            (out, 1, 8, _OUT_ELEMENTS),
            (other, 1, 8, _OUT_ELEMENTS),
            (other, 2, 8, _OUT_ELEMENTS),
            (other, 2, 64, _OUT_ELEMENTS),
            (other, 2, 64, _OUT_ELEMENTS // 2),
        )
        for case in cases:
            step(*case)
            step(*case)

        scratch = memory.malloc(host.nbytes)
        memory.free(scratch)
        step(*cases[-1])
    finally:
        worker.close()

    log = child_log.read_text()
    events = re.findall(r"Device orchestration ready|reusing bound device image|reusing static range image", log)
    assert events == ["Device orchestration ready", "reusing bound device image"] * len(cases) + [
        "reusing static range image"
    ], log


def test_graph_calendar_keeps_exact_argument_lookup(calendar_worker, st_platform, capfd, drain_host_log):
    worker, (out_a, out_b, prefix_out) = calendar_worker
    handle = worker.register(_build_callable(st_platform))

    _run(worker, handle, (out_a, prefix_out), _Invocation(mark=1, bucket=None))
    first, stored = _expect_events(drain_host_log(capfd), "graph_args", "MISS", "STORE")
    assert first == stored

    _run(worker, handle, (out_b, prefix_out), _Invocation(mark=2, bucket=None))
    second, stored_second = _expect_events(drain_host_log(capfd), "graph_args", "MISS", "STORE")
    assert second == stored_second != stored

    _run(worker, handle, (out_b, prefix_out), _Invocation(mark=1))
    _expect_events(drain_host_log(capfd), "graph_bucket", "MISS", "STORE")

    _run(worker, handle, (out_b, prefix_out), _Invocation(mark=1, bucket=None))
    assert _expect_events(drain_host_log(capfd), "graph_args", "HIT") == (stored,)


def test_graph_calendar_runs_without_pgo(st_platform, st_device_ids, caplog, capfd, drain_host_log):
    caplog.set_level(logging.INFO, logger="simpler")
    target = _build_callable(st_platform)
    with _calendar_worker(st_platform, st_device_ids[0], disable_pgo=True) as (worker, (out_a, _, prefix_out)):
        handle = worker.register(target)
        for mark, bucket in enumerate((0, 0, 77, None), start=1):
            _run(worker, handle, (out_a, prefix_out), _Invocation(mark=mark, bucket=bucket))
            _expect_static_calendar(drain_host_log(capfd))


@pytest.mark.parametrize("disable_pgo", [False, True], ids=["pgo-on", "pgo-off"])
def test_outer_calendar_respects_worker_pgo_setting(
    st_platform, st_device_ids, caplog, capfd, drain_host_log, disable_pgo
):
    caplog.set_level(logging.INFO, logger="simpler")
    target = _build_callable(st_platform, entry="aicpu_orchestration_entry_outer")
    with _calendar_worker(st_platform, st_device_ids[0], disable_pgo=disable_pgo) as (worker, (out, _, prefix_out)):
        handle = worker.register(target)
        invocation = _Invocation(mark=1)
        for actions in (("MISS", "STORE"), ("HIT",)):
            _run(worker, handle, (out, prefix_out), invocation)
            log = drain_host_log(capfd)
            assert "graph_invocations=0" in log, log
            if disable_pgo:
                _expect_static_calendar(log)
            else:
                _expect_events(log, "outer", *actions)


def test_outer_calendar_respects_callable_pgo_setting(st_platform, st_device_ids, caplog, capfd, drain_host_log):
    caplog.set_level(logging.DEBUG, logger="simpler")
    target = _build_callable(st_platform, entry="aicpu_orchestration_entry_outer")
    with _calendar_worker(st_platform, st_device_ids[0]) as (worker, (out, _, prefix_out)):
        prefill = worker.register(target, disable_pgo=True)
        decode = worker.register(target)
        assert prefill.hashid != decode.hashid

        log = drain_host_log(capfd)
        assert len(re.findall(r"Uploaded chip callable(?: \(sim\))?:", log)) == 1, log

        invocation = _Invocation(mark=1)
        _run(worker, prefill, (out, prefix_out), invocation)
        _expect_static_calendar(drain_host_log(capfd))
        _run(worker, decode, (out, prefix_out), invocation)
        _expect_events(drain_host_log(capfd), "outer", "MISS", "STORE")
        _run(worker, prefill, (out, prefix_out), invocation)
        _expect_static_calendar(drain_host_log(capfd))
        worker.unregister(prefill)
        _run(worker, decode, (out, prefix_out), invocation)
        _expect_events(drain_host_log(capfd), "outer", "HIT")


@pytest.mark.platforms(["a5sim"])
@pytest.mark.parametrize("disable_at", ["worker", "startup", "dynamic"])
def test_graph_calendar_runs_without_pgo_in_l3_worker(st_platform, st_device_ids, caplog, disable_at):
    caplog.set_level(logging.INFO, logger="simpler")
    log_dir = Path(_bind_host_log_session_directory())
    worker = Worker(
        level=3,
        platform=st_platform,
        runtime="host_build_graph",
        device_ids=st_device_ids,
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
            for mark, bucket in enumerate((0, 0, 77, None), start=1):
                invocation = _Invocation(mark=mark, bucket=bucket)
                ctypes.memmove(host.base, sentinel.data_ptr(), host.nbytes)
                for buffer in buffers:
                    worker.copy_to(buffer, host)
                worker.run(submit, _graph_args(buffers, sentinel.shape, 2, invocation))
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
    st_platform, st_device_ids, caplog, capfd, drain_host_log, disable_at
):
    caplog.set_level(logging.INFO, logger="simpler")
    target = _build_callable(st_platform)
    with _calendar_worker(st_platform, st_device_ids[0], disable_pgo=disable_at == "worker") as (worker, buffers):
        handle = worker.register(target, disable_pgo=disable_at == "callable")
        _check_structure_mismatch(worker, buffers, handle, lambda: drain_host_log(capfd), disable_at is not None)


def _check_structure_mismatch(worker, buffers, handle, read_log, disable_pgo):
    out_a, out_b, prefix_out = buffers
    _run(worker, handle, (out_a, prefix_out), _Invocation(mark=1), blocks=4, shape_blocks=True)
    first = read_log()

    for bucket in (0, 77, None):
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


def test_graph_calendar_reuses_bucket_across_heap_offsets(calendar_worker, st_platform, capfd, drain_host_log):
    worker, (out_a, out_b, _) = calendar_worker
    handle = worker.register(_build_callable(st_platform, entry="aicpu_orchestration_entry_heap_layout"))
    args = (worker, handle, (out_a, out_b), _Invocation(mark=1))

    _run(*args, tensor_elements=256)
    miss, original = _expect_events(drain_host_log(capfd), "graph_bucket", "MISS", "STORE")
    assert miss == original

    # Swapping which scratch buffer is largest changes the offsets.
    _run(*args, tensor_elements=512)
    assert _expect_events(drain_host_log(capfd), "graph_bucket", "HIT") == (original,)

    _run(*args, tensor_elements=448)
    assert _expect_events(drain_host_log(capfd), "graph_bucket", "HIT") == (original,)
    _run(*args, tensor_elements=320)
    assert _expect_events(drain_host_log(capfd), "graph_bucket", "HIT") == (original,)


def test_graph_calendar_samples_one_invocation_per_bucket(calendar_worker, st_platform, capfd, drain_host_log):
    worker, (out_a, out_b, prefix_out) = calendar_worker
    handle = worker.register(_build_callable(st_platform))

    _run(worker, handle, (out_a, prefix_out), _Invocation(mark=1), prefix=_Invocation(mark=2))
    reused, miss, stored = _expect_events(drain_host_log(capfd), "graph_bucket", "REUSE", "MISS", "STORE")
    assert reused == miss == stored

    _run(worker, handle, (out_b, prefix_out), _Invocation(mark=3, bucket=42), prefix=_Invocation(mark=4))
    hit, miss, stored_other = _expect_events(drain_host_log(capfd), "graph_bucket", "HIT", "MISS", "STORE")
    assert hit == stored
    assert miss == stored_other != stored


def _exercise_retry_after_publish_failure(library, device_id):
    fault = ctypes.CDLL(library, mode=ctypes.RTLD_GLOBAL)
    fault.arm_calendar_publish_fault.argtypes = []
    fault.arm_calendar_publish_fault.restype = None
    logging.getLogger("simpler").setLevel(logging.INFO)

    with _calendar_worker("a5sim", device_id) as (worker, (out_a, out_b, prefix_out)):
        handle = worker.register(_build_callable("a5sim"))
        fault.arm_calendar_publish_fault()
        with pytest.raises(RuntimeError, match=r"prepare_native_run failed with code -1000\b"):
            _run(worker, handle, (out_a, prefix_out), _Invocation(mark=1))
        assert _flush_host_log()
        print(_RETRY_MARKER, file=sys.stderr, flush=True)

        _run(worker, handle, (out_a, prefix_out), _Invocation(mark=2))
        _run(worker, handle, (out_b, prefix_out), _Invocation(mark=3))
        assert _flush_host_log()


@pytest.mark.platforms(["a5sim"])
@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux ELF symbol interposition")
def test_graph_calendar_retries_after_failed_bind(st_device_ids, tmp_path):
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
        [sys.executable, str(Path(__file__).resolve()), str(library), str(st_device_ids[0])],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    failed, marker, retried = result.stderr.partition(_RETRY_MARKER)
    assert marker, result.stderr
    assert "publishing this run's image failed" in failed, failed
    (miss,) = _expect_events(failed, "graph_bucket", "MISS")
    assert _expect_events(retried, "graph_bucket", "MISS", "STORE", "HIT") == (miss, miss, miss)


if __name__ == "__main__":
    _exercise_retry_after_publish_failure(sys.argv[1], int(sys.argv[2]))


def test_graph_only_pgo_reuses_graph_without_outer_cache_or_sampling(
    calendar_worker, st_platform, capfd, drain_host_log
):
    worker, (out_a, out_b, outer_out) = calendar_worker
    handle = worker.register(_build_callable(st_platform, entry="aicpu_orchestration_entry_prefill_mixed"))

    graph_only = CallConfig()
    graph_only.calendar_pgo_mode = "graph_only"

    _run(
        worker,
        handle,
        (out_a, outer_out),
        _Invocation(mark=1, bucket=0),
        prefix=_Invocation(mark=2, graph=_OTHER_GRAPH),
        config=graph_only,
    )
    events = _ANY_EVENT.findall(drain_host_log(capfd))
    assert [(action, kind) for action, kind, _ in events] == [
        ("MISS", "graph_bucket"),
        ("STORE", "graph_bucket"),
    ], events
    stored_graph_key = events[1][2]

    for step in range(2, 6):
        _run(
            worker,
            handle,
            (out_b if step % 2 == 0 else out_a, outer_out),
            _Invocation(mark=step, bucket=0),
            prefix=_Invocation(mark=step + 1, graph=_OTHER_GRAPH),
            config=graph_only,
        )
        events = _ANY_EVENT.findall(drain_host_log(capfd))
        assert events == [("HIT", "graph_bucket", stored_graph_key)], events

    # Default mode on the same Worker still caches ordinary phases and reuses the trained Graph bucket.
    _run(
        worker,
        handle,
        (out_a, outer_out),
        _Invocation(mark=6, bucket=0),
        prefix=_Invocation(mark=7, graph=_OTHER_GRAPH),
    )
    events = _ANY_EVENT.findall(drain_host_log(capfd))
    assert ("HIT", "graph_bucket", stored_graph_key) in events, events
    assert any(action == "MISS" and kind == "outer" for action, kind, _ in events), events
    assert any(action == "STORE" and kind == "outer" for action, kind, _ in events), events


def test_disabled_pgo_skips_all_calendar_cache_events(calendar_worker, st_platform, capfd, drain_host_log):
    worker, (out_a, out_b, outer_out) = calendar_worker
    handle = worker.register(_build_callable(st_platform, entry="aicpu_orchestration_entry_prefill_mixed"))

    disabled = CallConfig()
    disabled.calendar_pgo_mode = "disabled"
    for step in (1, 2):
        _run(
            worker,
            handle,
            (out_a if step == 1 else out_b, outer_out),
            _Invocation(mark=step, bucket=0),
            prefix=_Invocation(mark=step + 1, graph=_OTHER_GRAPH),
            config=disabled,
        )
        assert _ANY_EVENT.findall(drain_host_log(capfd)) == []
