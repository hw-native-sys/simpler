# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Offline regression tests for the maintainer PR ledger command."""

import io
import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

CHECKER = Path(__file__).resolve().parents[1] / "scripts" / "reconcile_prs.py"
MERGE_SHA = "a" * 40
TIP = "b" * 40


class LedgerAuditTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.before = Path(temp.name) / "before"
        self.after = Path(temp.name) / "after"
        self.write_ledger(self.before, archived=False)
        self.write_ledger(self.after, archived=True)

    @staticmethod
    def write_ledger(directory, *, archived):
        directory.mkdir()
        for name, heading in (("action-table.md", "PRs targeting main"), ("watchlist.md", "PRs (active)")):
            rows = [f"## {heading}", "| #11 | Await build review |"]
            if not archived:
                rows.append("| #10 | Await build review |")
            rows.append("## Archived PRs")
            if archived:
                rows.append(f"| #10 | Merged to main at {MERGE_SHA[:9]} |")
            if name == "watchlist.md":
                rows.extend(["## Merged / closed follow-ups", "- #20 run the post-merge hardware test"])
            (directory / name).write_text("\n".join(rows) + "\n")
        wakes = {"12": {"action": "Request review", "wake": "review received"}}
        if not archived:
            wakes["10"] = {"action": "Request review", "wake": "review received"}
        data = {
            "active_pr_wakes": wakes,
            "pending_wakes": ["11 review build" if archived else "10-11 review build", "20 post-merge hardware test"],
            "independent_post_merge_wakes": [20],
        }
        (directory / "checkpoint.json").write_text(json.dumps(data))

    def github(self, args, **kwargs):
        endpoint = next((arg for arg in args if arg.startswith("repos/")), "")
        if "/pulls?" in endpoint:
            output = "11\n12\n"
        elif "/compare/" in endpoint:
            output = "ahead"
        elif "graphql" in args:
            merged = {
                "__typename": "PullRequest",
                "number": 10,
                "state": "MERGED",
                "baseRefName": "main",
                "mergedAt": "2026-01-01T12:00:00Z",
                "mergeCommit": {"oid": MERGE_SHA},
            }
            output = json.dumps({"data": {"repository": {"ref": {"target": {"oid": TIP}}, "p10": merged}}})
        else:
            self.fail(f"Unexpected external call: {args!r}")
        return subprocess.CompletedProcess(args, 0, output, "")

    def check(self, ledger, *, with_baseline=False, github=None):
        args = [str(CHECKER), "--ledger", str(ledger), "--repo", "example/project"]
        if with_baseline:
            args.extend(["--baseline", str(self.before)])
        output = io.StringIO()
        with patch.object(sys, "argv", args), patch("subprocess.run", side_effect=github or self.github):
            with redirect_stdout(output), self.assertRaises(SystemExit) as result:
                runpy.run_path(str(CHECKER), run_name="__main__")
        return result.exception.code, json.loads(output.getvalue())

    def test_old_merge_is_stale_until_archived_with_evidence(self):
        code, report = self.check(self.before)
        self.assertEqual(code, 1)
        self.assertEqual([(row["number"], row["merge_commit"]) for row in report["stale"]], [(10, MERGE_SHA)])
        self.assertEqual(self.check(self.after, with_baseline=True)[0], 0)
        archive = self.after / "action-table.md"
        archive.write_text(archive.read_text().replace(MERGE_SHA[:9], "ccccccccc"))
        code, report = self.check(self.after, with_baseline=True)
        self.assertEqual(code, 1)
        self.assertTrue(any("#10" in error for error in report["preservation_errors"]))

    def test_dropped_actions_are_detected_when_identifiers_remain(self):
        file = self.after / "checkpoint.json"
        data = json.loads(file.read_text())
        data["pending_wakes"].clear()
        data["active_pr_wakes"].clear()
        file.write_text(json.dumps(data))
        watch = self.after / "watchlist.md"
        watch.write_text(watch.read_text().split("## Merged / closed follow-ups")[0])
        code, report = self.check(self.after, with_baseline=True)
        self.assertEqual(code, 1)
        for number in (11, 12, 20):
            with self.subTest(number=number):
                self.assertTrue(any(f"#{number}" in error for error in report["preservation_errors"]))

    def test_failed_inventory_is_incomplete(self):
        def unavailable(args, **kwargs):
            return subprocess.CompletedProcess(args, 1, "", "service unavailable")

        code, report = self.check(self.after, with_baseline=True, github=unavailable)
        self.assertEqual(code, 2)
        self.assertTrue(report["unknown"])
        self.assertFalse(report["stale"])


if __name__ == "__main__":
    unittest.main()
