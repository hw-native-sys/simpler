#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Read a completed run's result while its successor is executing on the same streams (#2267).

The successor AIV signals entry and waits for the host to release it. For the
direct read, the host keeps the gate closed through both completion queries.
For the retained whole-stream synchronize, it opens the gate immediately before
synchronizing. A separate baseline reads the same result with no successor.
"""

import ctypes
from contextlib import ExitStack
from pathlib import Path

import pytest
from _task_interface import ChipCallable, ChipStorageTaskArgs, CoreCallable
from simpler.task_interface import CallConfig, ChipWorker

from simpler_setup import ensure_pto_isa_root
from simpler_setup.elf_parser import extract_text_section
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.a2a3.host_build_graph.worker_async_fifo.device_gate import device_gate_environment

_HERE = Path(__file__).resolve().parent
_KERNELS = _HERE / "kernels"
_GATE_INCLUDE = _HERE.parent / "a2a3/host_build_graph/worker_async_fifo/kernels"
# device_gate.h gives the entered and release words one 128-byte cache line each.
_GATE_BYTES = 2 * 128

# RunCompletionFence::Completion and RunExecutionState values in the probe report.
PENDING = 0
COMPLETE = 1
SUCCEEDED = 1

_PREDECESSOR_SLOT = 0
_SUCCESSOR_SLOT = 1
_GENERATION = 1


def _build_callable(platform: str, runtime: str) -> ChipCallable:
    compiler = KernelCompiler(platform=platform)
    gate = compiler.compile_incore(
        str(_KERNELS / "aiv/retention_gate.cpp"),
        core_type="aiv",
        pto_isa_root=ensure_pto_isa_root(),
        extra_include_dirs=[*compiler.get_platform_include_dirs(), str(_GATE_INCLUDE)],
    )
    orch = compiler.compile_orchestration(
        runtime_name=runtime, source_path=str(_KERNELS / "orchestration/retention_orch.cpp")
    )
    return ChipCallable.build(
        signature=[],
        func_name="aicpu_orchestration_entry",
        binary=orch,
        children=[(0, CoreCallable.build(signature=[], binary=extract_text_section(gate)))],
    )


class _Fixture:
    def __init__(self, platform: str, runtime: str, device_id: int):
        self.worker = ChipWorker()
        self.worker.init(device_id, RuntimeBuilder(platform).get_binaries(runtime))
        handle = self.worker.register_callable(_build_callable(platform, runtime))
        self.cid = self.worker._resolve_handle(handle).slot_id
        self.config = CallConfig()
        self.config.outer_calendar_hash = 0
        # The first launch after publishing AICore code replaces a stale stream.
        # Complete it before the two runs share that stream.
        self._run_once_normally()

    def _prepare(self, slot: int, gate_addr: int = 0):
        args = ChipStorageTaskArgs()
        args.add_scalar(gate_addr)
        return self.worker._prepare_native_run_with_pipeline_lease(
            self.cid, args, slot_id=slot, generation=_GENERATION, config=self.config
        )

    def _run_once_normally(self):
        run = self._prepare(_PREDECESSOR_SLOT)
        try:
            self.worker._launch_native_run(run)
            self.worker._wait_native_run(run)
        finally:
            self.worker._finalize_native_run(run)

    def arm(self, *, launch_successor: bool = True, use_retained_sync: bool = False) -> dict:
        with ExitStack() as cleanup:
            gate_addr = 0
            if launch_successor:
                gate_addr = self.worker.malloc(_GATE_BYTES)
                cleanup.callback(self.worker.free, gate_addr)
                zeroes = ctypes.create_string_buffer(_GATE_BYTES)
                self.worker.copy_to(gate_addr, ctypes.addressof(zeroes), _GATE_BYTES)

            predecessor = self._prepare(_PREDECESSOR_SLOT)
            cleanup.callback(self.worker._finalize_native_run, predecessor)
            self.worker._launch_native_run(predecessor)
            successor = self._prepare(_SUCCESSOR_SLOT, gate_addr)
            cleanup.callback(self.worker._finalize_native_run, successor)
            return self.worker._probe_run_retention(
                predecessor,
                successor,
                successor_gate_addr=gate_addr,
                launch_successor=launch_successor,
                use_retained_sync=use_retained_sync,
            )

    def close(self):
        self.worker.finalize()


def _fixture_for(platform, device_ids, runtime):
    with device_gate_environment():
        fixture = _Fixture(platform, runtime, int(device_ids[0]))
        try:
            yield fixture
        finally:
            fixture.close()


@pytest.fixture
def retention_tmr(st_platform, st_device_ids):
    yield from _fixture_for(st_platform, st_device_ids, "tensormap_and_ringbuffer")


@pytest.fixture
def retention_hbg(st_platform, st_device_ids):
    yield from _fixture_for(st_platform, st_device_ids, "host_build_graph")


def _assert_no_step_failed(report):
    failures = {key: value for key, value in report.items() if key.endswith("_rc") and value != 0}
    assert not failures, f"the fixture reported a failed step: {failures}"


def _assert_predecessor_decided(report):
    assert report["execution_state"] == SUCCEEDED, (
        f"the predecessor's record did not decide its run: state={report['execution_state']} "
        f"code={report['execution_code']} reason={report['execution_reason']!r}"
    )


def _check_gated_successor(retention, *, use_retained_sync):
    report = retention.arm(use_retained_sync=use_retained_sync)
    _assert_no_step_failed(report)
    _assert_predecessor_decided(report)
    assert report["successor_started"], "the successor AIV did not enter its gate"
    assert report["successor_completion_before_read"] == PENDING, report
    return report


def check_result_reads_while_successor_runs(retention):
    report = _check_gated_successor(retention, use_retained_sync=False)
    assert report["successor_completion_after_read"] == PENDING, report


def check_retained_synchronize_waits_for_the_successor(retention):
    report = _check_gated_successor(retention, use_retained_sync=True)
    assert report["successor_completion_after_read"] == COMPLETE, report


def check_record_decides_the_run_with_no_successor(retention):
    report = retention.arm(launch_successor=False)
    _assert_no_step_failed(report)
    _assert_predecessor_decided(report)
    assert not report["successor_started"]


# Both runtimes publish the record and both own the streams, so each check runs
# against each. The runtime marker is what the session's runtime filter reads;
# the checks themselves are runtime-agnostic.


@pytest.mark.platforms(["a2a3", "a5"])
@pytest.mark.device_count(1)
@pytest.mark.runtime("tensormap_and_ringbuffer")
def test_result_reads_while_successor_runs_tmr(retention_tmr):
    check_result_reads_while_successor_runs(retention_tmr)


@pytest.mark.manual(["a5"])
@pytest.mark.platforms(["a2a3", "a5"])
@pytest.mark.device_count(1)
@pytest.mark.runtime("tensormap_and_ringbuffer")
def test_retained_synchronize_waits_for_the_successor_tmr(retention_tmr):
    check_retained_synchronize_waits_for_the_successor(retention_tmr)


@pytest.mark.manual(["a5"])
@pytest.mark.platforms(["a2a3", "a5"])
@pytest.mark.device_count(1)
@pytest.mark.runtime("tensormap_and_ringbuffer")
def test_record_decides_the_run_with_no_successor_tmr(retention_tmr):
    check_record_decides_the_run_with_no_successor(retention_tmr)


@pytest.mark.platforms(["a2a3", "a5"])
@pytest.mark.device_count(1)
@pytest.mark.runtime("host_build_graph")
def test_result_reads_while_successor_runs_hbg(retention_hbg):
    check_result_reads_while_successor_runs(retention_hbg)


@pytest.mark.platforms(["a2a3", "a5"])
@pytest.mark.device_count(1)
@pytest.mark.runtime("host_build_graph")
def test_retained_synchronize_waits_for_the_successor_hbg(retention_hbg):
    check_retained_synchronize_waits_for_the_successor(retention_hbg)


@pytest.mark.platforms(["a2a3", "a5"])
@pytest.mark.device_count(1)
@pytest.mark.runtime("host_build_graph")
@pytest.mark.manual(["a5"])
def test_record_decides_the_run_with_no_successor_hbg(retention_hbg):
    check_record_decides_the_run_with_no_successor(retention_hbg)
