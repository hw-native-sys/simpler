# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Keep every reusable CI job on the shared preparation order.

The skeleton is copied into each workflow on purpose: the run payload is the
job's own content. Only the Network1 timer and the two conditional PR checks
may precede the target checkout. Jobs keep the shared order of the preparation
steps they include and install the environment exactly once.
"""

from pathlib import Path

import pytest
import yaml

WORKFLOW_DIR = Path(__file__).parents[3] / ".github/workflows"

PR_CHECKS = ("Checkout trusted PR checks", "Recheck the PR before checkout")

PREPARATION = (
    "Checkout target",
    "Validate manual mode",
    "Checkout Python setup action",
    "Set up Python",
    "Verify Python >= 3.10",
    "Set up C++ compiler",
    "Verify provisioned toolchain",
    "Cache pip packages",
    "Set up environment",
)


def _job_workflows() -> list[str]:
    # _detect-changes.yml produces job gates rather than running a job body.
    return sorted(path.name for path in WORKFLOW_DIR.glob("_*.yml") if path.name != "_detect-changes.yml")


@pytest.mark.parametrize("workflow", _job_workflows())
def test_preparation_steps_keep_their_order(workflow: str) -> None:
    # BaseLoader keeps a bare `on:` a string, and every workflow on disk is
    # checked without being listed here.
    document = yaml.load((WORKFLOW_DIR / workflow).read_text(), Loader=yaml.BaseLoader)
    jobs = list(document["jobs"].values())
    assert len(jobs) == 1, workflow
    steps = jobs[0]["steps"]
    if workflow == "_st-network1.yml":
        timer, *steps = steps
        assert timer["name"] == "Record Network1 job start"
        assert "if" not in timer
        assert all("network1-job-start" not in step.get("run", "") for step in steps)
    if "pr_number" in document["on"]["workflow_call"].get("inputs", {}):
        checks, steps = steps[: len(PR_CHECKS)], steps[len(PR_CHECKS) :]
        assert tuple(step["name"] for step in checks) == PR_CHECKS, workflow
        assert all(step.get("if") == "inputs.pr_number != ''" for step in checks), workflow
    names = [step["name"] for step in steps]
    assert set(PR_CHECKS).isdisjoint(names), workflow
    assert names[0] == "Checkout target", workflow
    present = [name for name in names if name in PREPARATION]
    assert present == [name for name in PREPARATION if name in present], workflow
    assert names.count("Set up environment") == 1, workflow
