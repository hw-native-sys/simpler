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
import os
import sys
from pathlib import Path

import pytest
from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.task_interface import ArgDirection, _bind_host_log_session_directory

from simpler_setup import SceneTestCase, scene_test
from simpler_setup.scene_test import (
    _bind_l3_scene_group,
    build_output_prefix,
    effective_diagnostic_options,
    standalone_pytest_options,
)

from .main import capture_stderr, identity, ready_path, run, write_json
from .native import CASE_DIR, KERNEL_CONFIG, PROGRAM, RUNTIME, compile_program

CASE = json.loads((CASE_DIR / "case.json").read_text())
MODEL = json.loads(KERNEL_CONFIG.read_text())


@pytest.mark.mpi_owns_launcher
@pytest.mark.device_count(CASE["device_count"])
@scene_test(level=3, runtime=RUNTIME, automatic_admission=True)
class TestDeepSeekV41K5(SceneTestCase):
    MANAGES_DIAGNOSTICS = True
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
        ready = ready_path()
        if not ready.is_file() or json.loads(ready.read_text()) != identity(CASE):
            raise ValueError("Run K5 prepare and verify for this checkout before acquiring cards")
        chip, _ = compile_program(cache_only=True)
        return chip

    def test_run(self, st_platform, st_device_ids, request, monkeypatch, capfd):
        if not self._matching_cases(st_platform, request):
            pytest.skip(f"No K5 case matched the selection on {st_platform}")
        options = standalone_pytest_options(request)
        rounds = options["rounds"]
        diagnostics = effective_diagnostic_options(
            rounds,
            chip_swimlane=options["enable_chip_swimlane"],
            dump_args=options["dump_args"],
            pmu=options["enable_pmu"],
            dep_gen=options["enable_dep_gen"],
            scope_stats=options["enable_scope_stats"],
            swimlane_overhead=options["enable_swimlane_overhead"],
        )
        collect_timing = rounds > 1 or bool(diagnostics.chip_swimlane)
        if collect_timing:
            monkeypatch.setenv("SIMPLER_DEVICE_STRACE_ENABLE", "1")
        else:
            monkeypatch.delenv("SIMPLER_DEVICE_STRACE_ENABLE", raising=False)
        report_dir = os.environ.get("DSV41_REPORT_DIR")
        report = Path(report_dir).resolve() if report_dir else build_output_prefix("dsv41-k5")
        output = report / PROGRAM
        output.mkdir(parents=True, exist_ok=True)
        (output / "run.json").unlink(missing_ok=True)
        log = output / ("strace.log" if collect_timing else "runtime.log")
        topology = MpiDirectTopology.local(st_platform, RUNTIME, device_ids=st_device_ids)
        # Bind the launcher's spool before MPI starts so every colocated rank
        # writes to it and the report survives the rank processes exiting.
        spool = Path(_bind_host_log_session_directory())
        with capfd.disabled(), capture_stderr(log, spool):
            print(f"K5 reports: {report}", flush=True)
            status = run_supervisor(
                topology,
                "tests.st.a5.host_build_graph.deepseek_v41_full_model.test_deepseek_v41_full_model:_replay",
                controller_entry="app",
                app_args=(
                    str(output),
                    json.dumps(
                        {"rounds": rounds, "full_accuracy": not options["skip_golden"], **diagnostics._asdict()}
                    ),
                ),
            )
        assert status == 0, f"K5 MPI job exited with {status}. See {log}"


def _replay():
    """Run the prepared K5 program on the actual MPI chip inventory."""
    output = Path(sys.argv[1])
    options = json.loads(sys.argv[2])
    rounds = options.pop("rounds")
    full_accuracy = options.pop("full_accuracy")
    diagnostics = effective_diagnostic_options(rounds, **options)
    worker, _, handles = _bind_l3_scene_group([TestDeepSeekV41K5], "a5")
    devices, _ = worker._l3_chip_inventory()
    allocation = {int(value) for value in os.environ["TASK_DEVICE"].split(",")}
    if len(devices) != CASE["device_count"] or len(set(devices)) != len(devices) or not set(devices) <= allocation:
        raise ValueError("K5 requires two distinct A5 devices from the TaskQueue allocation")
    result = run(
        worker,
        handles[TestDeepSeekV41K5][PROGRAM],
        tuple(MODEL["host_tensor_indices"]),
        output,
        rounds=rounds,
        diagnostics=diagnostics,
        full_accuracy=full_accuracy,
    )
    write_json(output / "run.json", {"devices": devices, "provenance": identity(CASE), **result})
