#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Graph Execution replays dynamic tensor and scalar bindings across config-keyed Graphs."""

import ctypes
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, RuntimeEnv, TaskArgs, TensorArgType
from simpler.worker import Worker

from simpler_setup import SceneTestCase, TaskArgsBuilder, TensorArg, scene_test
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.scene_test import _bound_host_logs, compile_chip_callable_spec
from simpler_setup.tools.hbg.bind_phases import parse_binds


@pytest.fixture(scope="class")
def st_worker(_isolated_l2_worker):
    """Keep the fixed heap capacity in a context dedicated to this workload."""
    return _isolated_l2_worker


@pytest.mark.scheduler_mode("calendar")
@scene_test(level=2, runtime="host_build_graph")
class TestGraphExecutionHostBuildGraphA5(SceneTestCase):
    RTOL = 1e-5
    ATOL = 1e-5

    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/graph_execution_orch.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.IN, D.IN, D.OUT, D.OUT, D.OUT],
        },
        "incores": [
            {
                "func_id": 0,
                "source": "../vector_example/kernels/aiv/kernel_add.cpp",
                "core_type": "aiv",
                "signature": [D.IN, D.IN, D.OUT],
            },
            {
                "func_id": 1,
                "source": "../vector_example/kernels/aiv/kernel_add_scalar.cpp",
                "core_type": "aiv",
                "signature": [D.IN, D.OUT],
            },
            {
                "func_id": 2,
                "source": "../vector_example/kernels/aiv/kernel_mul.cpp",
                "core_type": "aiv",
                "signature": [D.IN, D.IN, D.OUT],
            },
        ],
    }

    # The seed, largest Graph and all arguments fit in 448 KiB.
    # Separate output ranges for all three Graphs would exceed it.
    CASES = [
        {
            "config": {"runtime_env": {"ring_heap": 448 * 1024}},
            "name": "record_then_replay_1d",
            "platforms": ["a5sim", "a5"],
            "manual": ["a5sim"],
            "params": {"shape": (128 * 128,)},
        },
        {
            "config": {"runtime_env": {"ring_heap": 448 * 1024}},
            "name": "record_then_replay_2d",
            "platforms": ["a5sim", "a5"],
            "params": {"shape": (128 * 128, 1)},
        },
    ]

    def generate_args(self, params):
        shape = params["shape"]
        return TaskArgsBuilder(
            TensorArg("a", torch.full(shape, 2.0, dtype=torch.float32)),
            TensorArg("b", torch.full(shape, 3.0, dtype=torch.float32)),
            TensorArg("output_1", torch.zeros(shape, dtype=torch.float32)),
            TensorArg("output_3", torch.zeros(shape, dtype=torch.float32)),
            TensorArg("output_5", torch.zeros(shape, dtype=torch.float32)),
        )

    def compute_golden(self, args, params):
        base = args.a + args.b
        args.output_1[:] = (base + 1.0) * (base + 2.0)
        args.output_3[:] = (base + 100.0) * (base + 4.0)
        args.output_5[:] = (base + 5.0) * (base + 6.0)

    @pytest.mark.platforms(["a5sim"])
    def test_repeated_aicore_so_load(self, st_platform, st_worker):
        self._run_and_validate_l2(st_worker, self.build_callable(st_platform), self.CASES[1], rounds=180)


@pytest.mark.platforms(["a5sim"])
@pytest.mark.runtime("host_build_graph")
@pytest.mark.device_count(1)
def test_failed_graph_bind_keeps_orchestration_trace(
    st_platform, st_device_ids, monkeypatch, capfd, drain_host_log, tmp_path
):
    monkeypatch.setenv("SIMPLER_HBG_BIND_BREAKDOWN_ENABLE", "1")
    workload = TestGraphExecutionHostBuildGraphA5()
    spec = workload.CALLABLE
    # Only Graph children use the multiply kernel. Its missing registration
    # leaves orchestration intact and rejects the Graph during bind.
    invalid = {**spec, "incores": [kernel for kernel in spec["incores"] if kernel["func_id"] != 2]}
    callable_obj = compile_chip_callable_spec(
        invalid, st_platform, "host_build_graph", (__name__, "unregistered_graph_child", st_platform)
    )
    worker = workload._create_worker(
        st_platform, int(st_device_ids[0]), runtime_env=RuntimeEnv(**workload.CASES[1]["config"]["runtime_env"])
    )
    try:
        with pytest.raises(RuntimeError):
            workload._run_and_validate_l2(worker, callable_obj, workload.CASES[1], skip_golden=True)
        log = drain_host_log(capfd)
    finally:
        worker.close()

    assert "Graph child has an unregistered callable" in log, log
    path = tmp_path / "failed-bind.log"
    path.write_text(log, encoding="utf-8")
    binds = parse_binds([path])
    assert len(binds) == 1, log
    assert "graph_pack" in binds[0], log
    orch_spans = [line for line in log.splitlines() if " name=chip.run.bind.host_orch " in line]
    assert len(orch_spans) == 1, log
    assert "heap_used=" not in orch_spans[0]


_LANE_ERROR_AIV_SRC = """
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "async_kernel_api.h"
#include "inner_kernel.h"
#include "tensor.h"
#ifndef __gm__
#define __gm__
#endif
#ifndef __aicore__
#define __aicore__ [aicore]
#endif
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    const auto *in_t = reinterpret_cast<__gm__ Tensor *>(args[0]);
    auto *out_t = reinterpret_cast<__gm__ Tensor *>(args[1]);
    const int64_t inject = args[2];
    __gm__ int32_t *in_p = reinterpret_cast<__gm__ int32_t *>(in_t->buffer.addr) + in_t->start_offset;
    __gm__ int32_t *out_p = reinterpret_cast<__gm__ int32_t *>(out_t->buffer.addr) + out_t->start_offset;
    dcci(in_p, cache_line_t::SINGLE_CACHE_LINE);
    dsb((mem_dsb_t)0);
    *reinterpret_cast<volatile __gm__ int32_t *>(out_p) = *reinterpret_cast<volatile const __gm__ int32_t *>(in_p) + 1;
    dcci(out_p, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
    if (inject != 0) {
        auto *control = reinterpret_cast<__gm__ simpler::percounter::PercounterControl *>(
            load_global_context(args).async_image_address
        );
        auto *prepare = reinterpret_cast<__gm__ simpler::percounter::PercounterGraphPrepare *>(
            reinterpret_cast<__gm__ uint8_t *>(control) + control->graph_prepare_offset
        );
        const uint64_t start = get_sys_cnt_aicore();
        while (percounter_gm_read(prepare->test_hold_waiter_observed) == 0) {
            if (get_sys_cnt_aicore() - start >= PLATFORM_PROF_SYS_CNT_FREQ) {
                simpler::percounter::percounter_publish_lane_error(control, SchedulerGraphResult::INVALID_ARGUMENTS);
                return;
            }
        }
        if (control->test_hold_ready_step != 1 || percounter_gm_read(prepare->published_step) != 0) {
            simpler::percounter::percounter_publish_lane_error(control, SchedulerGraphResult::INVALID_ARGUMENTS);
            return;
        }
        auto ctx = get_async_ctx(args);
        (void)submit_ccu_mission(ctx, nullptr, 0, nullptr, 0);
    }
    dsb((mem_dsb_t)0);
    pipe_barrier(PIPE_ALL);
}
"""

_LANE_ERROR_ORCH_SRC = """
#include <array>
#include <cstdint>
#include "orchestration_api.h"
namespace {
constexpr int32_t kTasksPerGraph = 4, kGraphs = 4;
void graph_body(const GraphTaskArgs &args) {
    const auto &in = args.tensor(0).ref(), &out = args.tensor(1).ref();
    const std::array<uint32_t, 1> shape{in.shapes[0]};
    TensorCreateInfo tmp(shape.data(), 1, DataType::INT32);
    CoreTaskArgs a0;
    a0.add_input(in); a0.add_output(tmp); a0.add_scalar(int64_t{0});
    TaskOutputTensors cur = rt_submit_aiv_task(0, a0);
    for (int32_t i = 1; i < kTasksPerGraph - 1; ++i) {
        CoreTaskArgs ai;
        ai.add_input(cur.get_ref(0)); ai.add_output(tmp); ai.add_scalar(int64_t{0});
        cur = rt_submit_aiv_task(0, ai);
    }
    CoreTaskArgs al;
    al.add_input(cur.get_ref(0)); al.add_output(out); al.add_scalar(int64_t{0});
    (void)rt_submit_aiv_task(0, al);
}
}  // namespace
extern "C" {
__attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 4};
}
__attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto &seed = args.tensor(0).ref(), &res = args.tensor(1).ref(), &scr = args.tensor(2).ref();
    const std::array<uint32_t, 1> shape{seed.shapes[0]};
    TensorCreateInfo tmp(shape.data(), 1, DataType::INT32);
    const int64_t inject = args.scalar<int64_t>(0) != 0 ? int64_t{1} : int64_t{0};
    rt_set_outer_calendar_hash(inject);
    CoreTaskArgs f0;
    f0.launch_spec.set_may_defer(true);
    f0.add_input(seed); f0.add_output(tmp); f0.add_scalar(inject);
    TaskOutputTensors p0 = rt_submit_aiv_task(0, f0);
    for (int32_t g = 0; g < kGraphs; ++g) {
        const bool to_res = g % 2 != 0;
        GraphTaskArgs ga;
        ga.add_input(g == 0 ? p0.get_ref(0) : (to_res ? scr : res));
        ga.add_output(to_res ? res : scr);
        rt_submit_graph(&graph_body, ga, simpler::hbg::GraphSubmitOptions{0});
    }
}
}
"""


def _run_graph_wait_lane_error_pass(platform, device, workdir, inject_error):
    workdir = Path(workdir)
    compiler = KernelCompiler(platform=platform)
    variant = "sim" if platform.endswith("sim") else "onboard"
    src_dir = workdir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "orch.cpp").write_text(_LANE_ERROR_ORCH_SRC, encoding="utf-8")
    (src_dir / "aiv.cpp").write_text(_LANE_ERROR_AIV_SRC, encoding="utf-8")
    spec = {
        "orchestration": {
            "source": str(src_dir / "orch.cpp"),
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.IN, D.OUT, D.OUT, D.SCALAR],
        },
        "incores": [
            {
                "func_id": 0,
                "source": str(src_dir / "aiv.cpp"),
                "core_type": "aiv",
                "signature": [D.IN, D.OUT, D.SCALAR],
                "extra_include_dirs": [str(compiler.platform_dir / variant / "aicore")],
            }
        ],
    }
    callable_obj = compile_chip_callable_spec(
        spec, platform, "host_build_graph", (__name__, "lane_error_retire", platform)
    )
    worker = Worker(WorkerSpec(2, device_id=int(device)), platform=platform, runtime="host_build_graph")
    bufs = []
    try:
        handle = worker.register(callable_obj)
        worker.init()
        mem = worker.device_memory()
        for init_val in (10, -1, -1):
            t = torch.zeros((256,), dtype=torch.int32)
            t[0] = init_val
            b = mem.malloc(t.numel() * 4)
            worker.copy_to(b, t)
            bufs.append(b)
        args = TaskArgs()
        args.add_tensor(bufs[0].tensor(shapes=(256,), dtype=DataType.INT32), TensorArgType.INPUT)
        args.add_tensor(bufs[1].tensor(shapes=(256,), dtype=DataType.INT32), TensorArgType.OUTPUT_EXISTING)
        args.add_tensor(bufs[2].tensor(shapes=(256,), dtype=DataType.INT32), TensorArgType.OUTPUT_EXISTING)
        args.add_scalar(int(inject_error))
        cfg = CallConfig()
        cfg.enable_chip_swimlane = 2
        cfg.output_prefix = str(workdir / ("err_cap" if inject_error else "ok_cap"))
        if inject_error:
            with pytest.raises(RuntimeError) as failure:
                worker.run(handle, args, cfg)
            print(failure.value)
            if "failed with code 507018 " in str(failure.value):
                before = worker.scheduler_mode_publish_count
                with pytest.raises(RuntimeError, match="poisoned|a prior run's ordered cleanup failed"):
                    worker.run(handle, args, cfg)
                assert worker.scheduler_mode_publish_count == before
            return
        worker.run(handle, args, cfg)
        out = torch.zeros((256,), dtype=torch.int32)
        worker.copy_from(out, bufs[1])
        assert int(out[0].item()) == 10 + 1 + 4 * 4
        for b in reversed(bufs):
            mem.free(b)
    finally:
        worker.close()


def _run_graph_gate_test_process(platform, device, workdir, hold_library=None):
    if hold_library is None:
        _run_graph_wait_lane_error_pass(platform, device, workdir, inject_error=0)
        return

    ctypes.CDLL(hold_library, mode=ctypes.RTLD_GLOBAL)
    _run_graph_wait_lane_error_pass(platform, device, workdir, inject_error=1)
    for log in _bound_host_logs():
        print(log.read_text(errors="replace"))


def _run_graph_gate_test(platform, device, workdir, hold_library=None):
    code = (
        "import runpy, sys; "
        "case = runpy.run_path(sys.argv[1])['_run_graph_gate_test_process']; "
        "case(sys.argv[2], int(sys.argv[3]), sys.argv[4], *sys.argv[5:])"
    )
    command = [sys.executable, "-c", code, str(Path(__file__).resolve()), platform, str(device), str(workdir)]
    if hold_library is not None:
        command.append(str(hold_library))
    result = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
    evidence = result.stdout + result.stderr
    assert result.returncode == 0, evidence
    return evidence


def _check_failed_graph_gate(directory, platform, host_logs):
    captures = list(directory.rglob("chip_swimlane_records.json"))
    if not captures:
        # STOP can leave the writer unretired. The predecessor emits -101 only
        # after a waiter has observed the held gate and published_step is zero.
        assert platform == "a5", host_logs
        error = re.search(
            r"(?:finalize_native_run|wait_native_run_completion) failed with code 507018 "
            r"\(run_id=(\d+) slot=(\d+) generation=(\d+) dispatch_id=(\d+)\)",
            host_logs,
        )
        assert error, host_logs
        assert re.search(r"Observed runtime status: -101 .* error=ASYNC_COMPLETION_INVALID\b", host_logs), host_logs
        run, slot, generation, dispatch = error.groups()
        release = f"gen={generation} disp={dispatch} slot={slot} run={run} proof=0 keep=1"
        assert re.search(rf"name=chip.run.borrow_release .* {release}\b", host_logs), host_logs
        return

    assert len(captures) == 1, captures
    capture = json.loads(captures[0].read_text(encoding="utf-8"))
    assert capture["metadata"]["collection"]["execution_end"]["status"] == -101  # ASYNC_COMPLETION_INVALID
    events = capture["calendar_task_events"]
    ended = {int(r["task_id"]) for r in events["records"] if r["kind"] == "kernel_end"}
    assert ended <= {0}
    assert not any(r["kind"] in {"sync_all_issued", "sync_all_received"} for r in events["boundary_records"])


@pytest.mark.platforms(["a5sim", "a5"])
@pytest.mark.runtime("host_build_graph")
@pytest.mark.device_count(1)
@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux ELF symbol interposition")
def test_predecessor_lane_error_aborts_unready_graph_gate_and_recovers(
    st_platform, st_device_ids, tmp_path, monkeypatch
):
    device = int(st_device_ids[0])
    ascend_logs = tmp_path / "ascend"
    ascend_logs.mkdir()
    monkeypatch.setenv("ASCEND_PROCESS_LOG_PATH", str(ascend_logs))
    compiler = KernelCompiler(platform=st_platform)
    source = Path(__file__).with_name("support") / "hold_graph_ready.cpp"
    library = tmp_path / "hold_graph_ready.so"
    include_flags = [f"-I{path}" for path in compiler.get_orchestration_include_dirs("host_build_graph")]
    subprocess.run(
        ["c++", "-std=c++17", "-shared", "-fPIC", *include_flags, str(source), "-o", str(library), "-ldl"],
        check=True,
        timeout=60,
    )
    host_logs = _run_graph_gate_test(st_platform, device, tmp_path, hold_library=library)
    dev_logs = "\n".join(p.read_text(errors="replace") for p in sorted(ascend_logs.rglob("*.log")) if p.is_file())
    evidence = f"{host_logs}\n{dev_logs}"
    assert "ASYNC_COMPLETION_INVALID" in evidence, evidence
    assert "did not confirm exit" not in evidence and "cores did not prove retirement" not in evidence, evidence

    _check_failed_graph_gate(tmp_path / "err_cap", st_platform, host_logs)
    _run_graph_gate_test(st_platform, device, tmp_path)


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
