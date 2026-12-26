#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Invalid host-build-graph inputs fail with the documented invalid-argument status."""

import ctypes
import functools
import os
import subprocess

import pytest
import torch
from simpler import WorkerSpec
from simpler.task_interface import (
    ArgDirection,
    ChipCallable,
    CoreCallable,
    DataType,
    TaskArgs,
    TensorArgType,
    _host_log_dropped_records,
)
from simpler.worker import Worker

from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = "host_build_graph"
ORCHESTRATION_SOURCE = os.path.join(HERE, "kernels", "orchestration", "validation_orch.cpp")
CORE_SOURCE = os.path.join(HERE, "kernels", "core", "kernel_noop.cpp")

CASES = {
    "zero_block_num": 0,
    "mixed_subtask_overflow": 1,
    "unbound_owner_read": 2,
    "unbound_owner_write": 3,
    "sub_task_dependency": 4,
    "read_task_output": 5,
    "write_task_produced_tensor": 6,
    "read_alloc_tensors_output": 7,
    "wide_count_wraps_to_one": 8,
    "negative_count_wraps_to_one": 9,
    "larger_count_wraps_to_one": 10,
    "wide_count_first_overflow": 11,
    "wide_count_int64_min": 12,
    "wide_count_int64_max": 13,
}

_DAILY_VALIDATION_CASES = {
    "wide_count_wraps_to_one",
    "negative_count_wraps_to_one",
    "larger_count_wraps_to_one",
    "wide_count_int64_min",
}


@functools.cache
def _build_callable(platform: str) -> ChipCallable:
    compiler = KernelCompiler(platform=platform)
    pto_isa_root = ensure_pto_isa_root()
    include_dirs = list(compiler.get_orchestration_include_dirs(RUNTIME)) + [
        str(compiler.project_root / "src" / "common")
    ]

    aic_binary = compiler.compile_incore(
        source_path=CORE_SOURCE,
        core_type="aic",
        pto_isa_root=pto_isa_root,
        extra_include_dirs=include_dirs,
    )
    aiv_binary = compiler.compile_incore(
        source_path=CORE_SOURCE,
        core_type="aiv",
        pto_isa_root=pto_isa_root,
        extra_include_dirs=include_dirs,
    )
    orchestration = compiler.compile_orchestration(runtime_name=RUNTIME, source_path=ORCHESTRATION_SOURCE)
    return ChipCallable.build(
        signature=[ArgDirection.INOUT],
        func_name="aicpu_orchestration_entry",
        binary=orchestration,
        children=[
            (0, CoreCallable.build(signature=[], binary=aic_binary)),
            (1, CoreCallable.build(signature=[], binary=aiv_binary)),
            (2, CoreCallable.build(signature=[], binary=aiv_binary)),
        ],
    )


@pytest.mark.platforms(["a2a3sim", "a5sim"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(RUNTIME)
@pytest.mark.parametrize(
    "case_name",
    [
        pytest.param(name, marks=pytest.mark.manual(["a2a3sim", "a5sim"])) if name in _DAILY_VALIDATION_CASES else name
        for name in CASES
    ],
)
def test_invalid_input_reports_orchestration_error(st_platform, st_device_ids, case_name, capfd, drain_host_log):
    worker = Worker(WorkerSpec(2, device_id=int(st_device_ids[0])), platform=st_platform, runtime=RUNTIME)
    buffer = None
    dropped_before = _host_log_dropped_records()
    try:
        handle = worker.register(_build_callable(st_platform))
        worker.init()
        memory = worker.device_memory()

        host_value = torch.zeros(1, dtype=torch.int32)
        buffer = memory.malloc(host_value.nbytes)
        worker.copy_to(buffer, host_value)

        args = TaskArgs()
        args.add_tensor(buffer.tensor(shapes=(1,), dtype=DataType.INT32), TensorArgType.INOUT)
        args.add_scalar(CASES[case_name])
        code = 100801 if st_platform == "a2a3sim" else 5
        with pytest.raises(RuntimeError, match=rf"(run_runtime|run) failed with code -{code}\b"):
            worker.run(handle, args)

        log = drain_host_log(capfd)
        assert f"orch_error_code={code}" in log, log
        assert "INVALID_ARGS" in log, log
        dropped_after = _host_log_dropped_records()
        assert dropped_after == dropped_before, (
            f"host-log drop counter changed during invalid-input rejection: "
            f"before={dropped_before}, after={dropped_after}"
        )
    finally:
        if buffer is not None:
            memory.free(buffer)
        worker.close()


@pytest.mark.platforms(["a2a3sim", "a5sim", "wsesim"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(RUNTIME)
def test_orchestration_abi(st_platform, st_device_ids, tmp_path, capfd, drain_host_log):
    compiler = KernelCompiler(st_platform)
    wse = st_platform == "wsesim"
    producer = (
        "rt_submit_wse_task(0, task, {.placement = {{2}}})"
        if wse
        else "rt_submit_task_with_resource_deps(kernels, task, nullptr, 0)"
    )
    source = tmp_path / "probe.cpp"
    source.write_text(
        '#include "orchestration_api.h"\n'
        'extern "C" unsigned table_size() { return sizeof(OrchOps); }\n'
        'extern "C" void probe(const ChipTaskArgs &args) {\n'
        "    rt_set_outer_calendar_hash(args.scalar<uint64_t>(0));\n"
        "    CoreTaskArgs task;\n"
        "    MixedKernels kernels;\n"
        "    kernels.aiv0_kernel_id = 0;\n"
        f"    const TaskId first = {producer}.task_id();\n"
        "    if (args.scalar<int64_t>(0)) rt_submit_task_with_resource_deps(kernels, task, &first, 1);\n"
        "}\n"
    )
    binary = compiler.compile_orchestration(RUNTIME, str(source))
    if not wse:
        shared = tmp_path / "probe.so"
        shared.write_bytes(binary)
        library = ctypes.CDLL(str(shared))
        check = library.framework_check_orch_abi
        check.argtypes = [ctypes.c_uint32] * 3
        check.restype = ctypes.c_bool
        size = library.table_size()
        assert check(3, size, 0) and check(3, size, 1)
        assert not check(2, size, 0) and not check(4, size, 0)
        assert not check(3, size - 1, 0) and not check(3, size + 1, 0)
        assert not check(3, size, 3)

        source.write_text(
            'extern "C" void probe(const void *) {}\n'
            'extern "C" void framework_bind_orch_context(void *) {}\n'
            'extern "C" void framework_finish_orch() {}\n'
            'extern "C" int simpler_host_log_bind_state(void *) { return 0; }\n'
        )
        missing = tmp_path / "missing.so"
        subprocess.run(["c++", "-shared", "-fPIC", str(source), "-o", str(missing)], check=True)
    source.write_text('#include <cstdint>\nextern "C" void kernel_entry(int64_t *) {}\n')
    kernel = compiler.compile_incore(str(source), core_type="" if wse else "aiv", pto_isa_root=ensure_pto_isa_root())
    child = CoreCallable.build(signature=[], binary=kernel)

    def chip(image):
        return ChipCallable.build(signature=[], func_name="probe", binary=image, children=[(0, child)])

    worker = Worker(WorkerSpec(2, device_id=int(st_device_ids[0])), platform=st_platform, runtime=RUNTIME)
    try:
        worker.init()
        if not wse:
            with pytest.raises(RuntimeError):
                worker.register(chip(missing.read_bytes()))
            assert "incompatible orchestration ABI" in drain_host_log(capfd)
        handle = worker.register(chip(binary))
        for count in (0, 1):
            args = TaskArgs()
            args.add_scalar(count)
            if count and st_platform != "a5sim":
                with pytest.raises(RuntimeError):
                    worker.run(handle, args)
                assert "INVALID_ARGS" in drain_host_log(capfd)
            else:
                worker.run(handle, args)
    finally:
        worker.close()
