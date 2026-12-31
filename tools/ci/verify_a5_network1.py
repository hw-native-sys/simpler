# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Require a passing test and three retired Direct MPI ranks for each A5 submission pair."""

import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from itertools import product
from pathlib import Path

from simpler_setup.test_environments import verify_result_files

CASE = "test_mpi_same_domain_peer_network1"
SUBMISSIONS = ("single", "explicit", "template")
EXPECTED = Counter(product(SUBMISSIONS, repeat=2))


def verify(run_dir: Path) -> None:
    if json.loads((run_dir / "cleanup.json").read_text()).get("complete") is not True:
        raise ValueError("Network1 task cleanup was not confirmed")
    for side in ("local", "remote"):
        if not (run_dir / f"{side}-task-id").read_text().strip():
            raise ValueError(f"Missing {side} task ID")

    results = run_dir / "pytest"
    plan_path = results / "results.plan.json"
    plan = json.loads(plan_path.read_text())
    if plan["platform"] != "a5" or plan["source"] != (run_dir / "revision.txt").read_text().strip():
        raise ValueError("A5 Network1 plan does not match the staged checkout")
    for name in ("revision.txt", "pins.sha256"):
        if (run_dir / "peer" / name).read_bytes() != (run_dir / name).read_bytes():
            raise ValueError(f"Network1 peer disagrees on {name}")

    # The matrix requires one successful execution per pair, without skipped retries.
    manifest = json.loads(plan_path.with_suffix(".results.json").read_text())
    files = [Path(path) for path in manifest["files"]]
    verify_result_files(plan_path, files, dispatcher=True)
    passed = Counter()
    for xml in files:
        for test in ET.parse(xml).iter("testcase"):
            transports = test.findall("properties/property[@name='l2_transport']")
            if len(transports) != 1 or transports[0].get("value") != "direct_mpi":
                raise ValueError(f"Expected Direct MPI in {xml}")
            passed[test.attrib["name"]] += 1
    expected = Counter(f"{CASE}[{first}-{second}]" for first, second in EXPECTED)
    if passed != expected:
        raise ValueError(f"A5 JUnit mismatch: missing {expected - passed}, unexpected {passed - expected}")

    receipts = Counter()
    for path in results.glob("parent-*/ascend/*/network1-result.json"):
        receipt = json.loads(path.read_text())
        if receipt["case"] != CASE:
            raise ValueError(f"Unexpected Network1 case in {path}")
        if receipt["cleanup"] != dict.fromkeys(("0", "1", "2"), "succeeded"):
            raise ValueError(f"Unconfirmed rank cleanup in {path}")
        receipts[receipt["first"], receipt["second"]] += 1
    if receipts != EXPECTED:
        raise ValueError(f"A5 receipt mismatch: missing {EXPECTED - receipts}, unexpected {receipts - EXPECTED}")
    print(f"**A5 Network1** • {len(receipts)}/9 Direct MPI cases passed, 27/27 ranks retired, both tasks retired.")
    for first, second in sorted(receipts):
        print(f"- `{CASE}[{first}-{second}]` passed")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
