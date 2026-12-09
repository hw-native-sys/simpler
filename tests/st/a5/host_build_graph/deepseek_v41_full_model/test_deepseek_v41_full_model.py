# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Hardware ST for two-card DSpark K5 on A5 HBG."""

import json
import logging
import os
from copy import deepcopy
from pathlib import Path

import pytest
from simpler.task_interface import ArgDirection

from simpler_setup import SceneTestCase, scene_test
from simpler_setup.log_config import TIMING
from simpler_setup.scene_test import build_output_prefix, effective_diagnostic_options, standalone_pytest_options

from .main import capture_stderr, identity, ready_path, run, write_json
from .native import AICPU_RUNTIME, CASE_DIR, KERNEL_CONFIG, PROGRAM, RUNTIME, compile_program

CASE = json.loads((CASE_DIR / "case.json").read_text())
MODEL = json.loads(KERNEL_CONFIG.read_text())


@scene_test(level=3, runtime=RUNTIME, automatic_admission=True)
class TestDeepSeekV41K5(SceneTestCase):
    MANAGES_DIAGNOSTICS = True
    RUNTIME = RUNTIME
    CALLABLE = {
        "callables": [
            {
                "name": PROGRAM,
                "orchestration": {
                    **MODEL["orchestration"],
                    "signature": [ArgDirection[name] for name in MODEL["orchestration"]["signature"]],
                },
            }
        ]
    }
    CASES = [
        {
            "name": PROGRAM,
            "platforms": ["a5"],
            "manual": True,
            "config": {"device_count": CASE["device_count"], "num_sub_workers": 0},
        }
    ]

    @classmethod
    def _compile_l3_chip_callable(cls, platform, entry):
        ready = ready_path(cls.RUNTIME)
        if not ready.is_file() or json.loads(ready.read_text()) != identity(CASE, cls.RUNTIME):
            raise ValueError("Run K5 prepare and verify for this checkout before acquiring cards")
        chip, _ = compile_program(cache_only=True, runtime=cls.RUNTIME)
        return chip

    def build_callable(self, platform):
        return getattr(type(self), "_st_chip_handles", {}) or super().build_callable(platform)

    @pytest.fixture(autouse=True)
    def _capture_worker_log(self, request, monkeypatch, capfd):
        # The rank processes inherit stderr and strace settings from Worker.init().
        options = standalone_pytest_options(request)
        rounds = options["rounds"]
        self._diagnostics = effective_diagnostic_options(
            rounds,
            chip_swimlane=options["enable_chip_swimlane"],
            core_swimlane=options["enable_core_swimlane"],
            dump_args=options["dump_args"],
            pmu=options["enable_pmu"],
            dep_gen=options["enable_dep_gen"],
            scope_stats=options["enable_scope_stats"],
            swimlane_overhead=options["enable_swimlane_overhead"],
            warn=False,
        )
        collect_timing = rounds > 1 or bool(self._diagnostics.chip_swimlane)
        if collect_timing:
            monkeypatch.setenv("SIMPLER_DEVICE_STRACE_ENABLE", "1")
        else:
            monkeypatch.delenv("SIMPLER_DEVICE_STRACE_ENABLE", raising=False)
        report_dir = os.environ.get("DSV41_REPORT_DIR")
        report = Path(report_dir).resolve() if report_dir else build_output_prefix("dsv41-k5")
        self._output = report / PROGRAM
        self._output.mkdir(parents=True, exist_ok=True)
        (self._output / "run.json").unlink(missing_ok=True)
        log = self._output / ("strace.log" if collect_timing else "runtime.log")
        with capfd.disabled(), capture_stderr(log):
            print(f"K5 reports: {report}", flush=True)
            logger = logging.getLogger("simpler")
            previous_level = logger.level
            if collect_timing:
                logger.setLevel(TIMING)
            try:
                yield
            finally:
                logger.setLevel(previous_level)

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        devices = list(worker._config["device_ids"])
        allocation = {int(value) for value in os.environ["TASK_DEVICE"].split(",")}
        if len(devices) != CASE["device_count"] or len(set(devices)) != len(devices) or not set(devices) <= allocation:
            raise ValueError("K5 requires two distinct A5 devices from the TaskQueue allocation")
        result = run(
            worker,
            compiled_callables[PROGRAM],
            tuple(MODEL["host_tensor_indices"]),
            self._output,
            rounds=kwargs["rounds"],
            diagnostics=self._diagnostics,
            core_swimlane_ring_size_mib=kwargs.get("core_swimlane_ring_size_mib", 0),
            full_accuracy=not kwargs["skip_golden"],
        )
        write_json(
            self._output / "run.json", {"devices": devices, "provenance": identity(CASE, self.RUNTIME), **result}
        )


@scene_test(level=3, runtime=AICPU_RUNTIME, automatic_admission=True)
class TestDeepSeekV41K5Aicpu(TestDeepSeekV41K5):
    RUNTIME = AICPU_RUNTIME
    CALLABLE = deepcopy(TestDeepSeekV41K5.CALLABLE)
