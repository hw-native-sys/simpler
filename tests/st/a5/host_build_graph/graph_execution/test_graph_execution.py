#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Graph Execution replays dynamic tensor and scalar bindings across config-keyed definitions."""

import pytest
import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import SceneTestCase, TaskArgsBuilder, TensorArg, scene_test
from simpler_setup.scene_test import compile_chip_callable_spec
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

    CASES = [
        {
            "name": "record_then_replay_1d",
            "platforms": ["a5sim", "a5"],
            "manual": ["a5sim"],
            "params": {"shape": (128 * 128,)},
        },
        {
            "name": "record_then_replay_2d",
            "platforms": ["a5sim", "a5"],
            "params": {"shape": (128 * 128, 1)},
        },
    ]

    def _build_config(self, config_dict, **kwargs):
        # The seed, largest Graph, and all execution arguments fit in 448 KiB.
        # The separate output ranges for all three Graphs exceed it.
        config = {"runtime_env": {"ring_heap": 448 * 1024}, **config_dict}
        return super()._build_config(config, **kwargs)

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
    # leaves orchestration intact and rejects the Definition during bind.
    invalid = {**spec, "incores": [kernel for kernel in spec["incores"] if kernel["func_id"] != 2]}
    callable_obj = compile_chip_callable_spec(
        invalid, st_platform, "host_build_graph", (__name__, "unregistered_graph_child", st_platform)
    )
    worker = workload._create_worker(st_platform, int(st_device_ids[0]))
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


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
