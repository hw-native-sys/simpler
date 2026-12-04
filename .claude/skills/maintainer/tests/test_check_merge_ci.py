# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise the merge CI gate against exact-head GitHub check snapshots."""

from __future__ import annotations

import importlib.util
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

HEAD = "a" * 40
CHECKER = Path(__file__).resolve().parents[1] / "scripts" / "check_merge_ci.py"
spec = importlib.util.spec_from_file_location("check_merge_ci", CHECKER)
assert spec is not None and spec.loader is not None
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


def check(name, status="COMPLETED", conclusion: str | None = "SUCCESS"):
    return {
        "__typename": "CheckRun",
        "id": name,
        "name": name,
        "status": status,
        "conclusion": conclusion,
        "detailsUrl": "https://example.org/checks/" + name,
    }


def page(nodes, *, sha=HEAD, total=None, end=None, state="SUCCESS"):
    contexts = {
        "nodes": nodes,
        "totalCount": len(nodes) if total is None else total,
        "pageInfo": {"hasNextPage": end is not None, "endCursor": end},
    }
    commit = {"oid": sha, "statusCheckRollup": {"state": state, "contexts": contexts}}
    return {
        "url": "https://example.org/repository/pull/5",
        "headRefOid": sha,
        "isDraft": False,
        "state": "OPEN",
        "reviewDecision": "APPROVED",
        "mergeStateStatus": "CLEAN",
        "commits": {"nodes": [{"commit": commit}]},
    }


class MergeCITest(unittest.TestCase):
    def run_check(self, first, second=None):
        def fetch(_args, cursor=None):
            return first if cursor is None else second

        stdout = io.StringIO()
        with patch.object(checker, "fetch_pr", side_effect=fetch), redirect_stdout(stdout):
            code = checker.main(["--repo", "example/project", "--pr", "5", "--head", HEAD])
        return code, json.loads(stdout.getvalue())

    def test_nonrequired_a5_check_still_running_blocks_merge_request(self):
        passed = [check(f"unit-{n}") for n in range(16)]
        skipped = [check(f"out-of-scope-{n}", conclusion="SKIPPED") for n in range(2)]
        pending = check("a5-onboard", status="IN_PROGRESS", conclusion=None)
        pending["isRequired"] = False
        first = page(passed + skipped, total=19, end="page-two", state="PENDING")
        code, result = self.run_check(first, page([pending], total=19, state="PENDING"))
        self.assertEqual(code, 1)
        self.assertEqual(result["total"], 19)
        self.assertEqual(result["counts"]["passing"], 16)
        self.assertEqual(result["counts"]["skipped"], 2)
        self.assertEqual(result["counts"]["pending"], 1)
        self.assertIn("a5-onboard", [item["name"] for item in result["blocking"]])

    def test_new_head_and_empty_coverage_cannot_prove_readiness(self):
        for snapshot in (page([check("build")], sha="b" * 40), page([])):
            with self.subTest(snapshot=snapshot):
                self.assertEqual(self.run_check(snapshot)[0], 2)

    def test_settled_passing_and_skipped_checks_clear_ci_gate(self):
        code, result = self.run_check(page([check("build"), check("other-arch", conclusion="SKIPPED")]))
        self.assertEqual(code, 0)
        self.assertEqual(result["counts"]["passing"], 1)
        self.assertEqual(result["counts"]["skipped"], 1)
        self.assertFalse(result["blocking"])


if __name__ == "__main__":
    unittest.main()
