# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise calendar, wait and source joins without a simulator."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from capture import read
from task_lanes import render


class TaskLanesTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name) / "d0"
        self.folder.mkdir()
        self.output = self.folder.parent / "out"
        self.spec: dict[str, Any] = {
            "default": {
                "composition_order": [0, 1],
                "tasks": {
                    "0": {"kernels": [8], "call": []},
                    "1": {"kernels": [8], "call": [0], "inputs": [{"task": 0, "tensor": "</script>"}]},
                },
            }
        }
        self.graph = {
            "runtime": "host_build_graph",
            "tasks": [{"task_id": str(i), "block_num": 1, "kernel_ids": [8]} for i in range(2)],
            "edges": [{"pred": "0", "succ": "1", "source": s} for s in ("explicit", "tensormap", "tensormap")],
        }
        self.write("wse_sram", {"device_id": 7})
        rows = [{"task": i, "block": 0, "tick": i} for i in range(2)]
        lane = [dict(row, core_id=0, pe_id=0, waits=[0] if row["task"] else [], sync_start=False) for row in rows]
        self.calendar = {"pe_start_ns": 1, "cores": [rows], "pes": [[lane]]}
        self.write("calendar", self.calendar)
        self.write("deps", self.graph)
        location = {"block_idx": 0, "core_id": 0, "pe_id": 0}
        word = {**location, "target": 1, "offset": 100}
        self.trace = {
            "metadata": {"scheduler_model": "calendar", "core_count": 1, "pes_per_core": 1, "pe_start_ns": 1},
            "chip_swimlane_level": 3,
            "tasks": [{"task_id": i, "block_num": 1, "sync_start": False, "waits": [0] if i else []} for i in range(2)],
            "pe_records": [
                dict(location, task_id=i, kind=kind, monotonic_ns=10 * i + 2 + j)
                for i in range(2)
                for j, kind in enumerate(("KERNEL_BEGIN", "KERNEL_END"))
            ]
            + [dict(location, task_id=1, kind="WAIT_PREDECESSORS", duration_ns=3, monotonic_ns=6)],
            "calendar_sync": [
                dict(word, role="predecessor", task_id=1, monotonic_ns=5, value=0),
                dict(word, role="completion", task_id=0, monotonic_ns=7, value=1),
                dict(word, role="predecessor", task_id=1, monotonic_ns=10, value=1),
            ],
        }
        self.write("chip_swimlane_records", self.trace)

    def write(self, name, value):
        (self.folder / f"{name}.json").write_text(json.dumps(value))

    def test_role_for_repeated_kernel(self):
        note = {
            "core": 0,
            "kernels": [8],
            "name": "Receiver",
            "steps": "Gather",
            "cards": [["Input"], ["Compute"], ["Output"]],
            "note": "One PE",
            "refs": [["Kernel", "https://example.org/src"]],
        }
        self.spec["blocks"] = {"7": {"1": {"0": note}}}
        for key, bad in (("core", 1), ("kernels", [9]), ("refs", []), ("cards", [[]])):
            old = note[key]
            note[key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                render(self.folder, self.spec, self.output)
            note[key] = old
        render(self.folder, self.spec, self.output)
        a, b = read(self.output / "trace.json")["ranks"][0]["tasks"]
        self.assertNotIn("explain", a["blocks"][0])
        self.assertEqual(b["blocks"][0]["explain"], note)

    def test_one_wait_for_overlapping_sources(self):
        render(self.folder, self.spec, self.output)
        (rank,) = read(self.output / "trace.json")["ranks"]
        (edge,) = rank["edges"]
        self.assertEqual(edge["origins"], ["call", "core", "tensormap"])
        self.assertEqual(edge["sources"].count("tensormap"), 2)
        self.assertEqual(edge["miss_cores"], [0])
        self.assertEqual(edge["first"]["0/0"], [3, 0, 1])
        self.assertEqual(rank["tasks"][1]["wait_peak"]["ns"], 3)
        self.assertIn(r"\u003c/script>", (self.output / "index.html").read_text())

    def test_incomplete_counter_evidence_is_unknown(self):
        self.trace["calendar_sync"].pop()
        self.write("chip_swimlane_records", self.trace)
        render(self.folder, {}, self.output)
        (edge,) = read(self.output / "trace.json")["ranks"][0]["edges"]
        self.assertEqual(edge["origins"], ["explicit_unresolved", "tensormap"])
        self.assertIsNone(edge["miss_cores"])

    def test_unjustified_call(self):
        self.graph["edges"] = [{"pred": "0", "succ": "1", "source": "creator"}]
        self.write("deps", self.graph)
        with self.assertRaisesRegex(ValueError, "explicit"):
            render(self.folder, self.spec, self.output)
        render(self.folder, {}, self.output)
        self.assertEqual(read(self.output / "trace.json")["ranks"][0]["edges"][0]["origins"], ["creator"])

    def test_bad_waits_or_placement(self):
        for name, changes in [("tasks", {"waits": []}), ("pe_records", {"core_id": 1})]:
            with self.subTest(name=name):
                events = self.trace[name]
                self.write("chip_swimlane_records", {**self.trace, name: [*events[:-1], {**events[-1], **changes}]})
                with self.assertRaises(ValueError):
                    render(self.folder, {}, self.output)

    def test_completion_coordinates_must_match_placement(self):
        records = self.trace["calendar_sync"]
        for field in ("block_idx", "core_id", "pe_id"):
            with self.subTest(field=field):
                bad = dict(records[1], **{field: 1})
                self.write("chip_swimlane_records", {**self.trace, "calendar_sync": [records[0], bad, records[2]]})
                with self.assertRaisesRegex(ValueError, "completion location"):
                    render(self.folder, {}, self.output / field)

    def test_completion_without_block_id(self):
        del self.trace["calendar_sync"][1]["block_idx"]
        self.write("chip_swimlane_records", self.trace)
        render(self.folder, {}, self.output)
        (rank,) = read(self.output / "trace.json")["ranks"]
        self.assertEqual(rank["edges"][0]["pub"], [0, None, 0, 5])

    def test_unannotated_single_pe(self):
        self.trace["metadata"]["pes_per_core"] = 4
        self.calendar["pes"][0].extend([[], [], []])
        self.write("calendar", self.calendar)
        self.write("chip_swimlane_records", self.trace)
        render(self.folder, {}, self.output)
        (rank,) = read(self.output / "trace.json")["ranks"]
        self.assertEqual(rank["edges"][0]["miss_cores"], [0])

    def test_noncontiguous_pe_subset(self):
        self.trace["metadata"]["pes_per_core"] = 4
        lane = self.calendar["pes"][0][0]
        self.calendar["pes"][0].extend([[], [], [dict(row, pe_id=3) for row in lane]])
        self.write("calendar", self.calendar)
        events = self.trace["pe_records"]
        self.trace["pe_records"] = [dict(x, pe_id=3) for x in events] + events
        self.write("chip_swimlane_records", self.trace)
        render(self.folder, {}, self.output)
        (rank,) = read(self.output / "trace.json")["ranks"]
        self.assertEqual(set(rank["tasks"][0]["blocks"][0]["pe"]), {"0", "3"})
        self.assertIsNone(rank["edges"][0]["miss_cores"])

    def test_wrong_pe_with_matching_count(self):
        self.trace["metadata"]["pes_per_core"] = 2
        self.calendar["pes"][0].append([])
        self.write("calendar", self.calendar)
        for entry in self.trace["pe_records"] + self.trace["calendar_sync"]:
            entry["pe_id"] = 1
        for entry in self.spec["default"]["tasks"].values():
            entry["pe_count"] = 1
        self.write("chip_swimlane_records", self.trace)
        with self.assertRaisesRegex(ValueError, "[Pp]lacement"):
            render(self.folder, self.spec, self.output)

    def test_transfer_preserves_repeated_reads(self):
        self.spec["transfers"] = [dict(task="1", label="Input", size=16, rows=[["role", [0, 0], [[0, 0], [0, 0]]]])]
        render(self.folder, self.spec, self.output)
        report = read(self.output / "trace.json")
        (route,) = report["transfers"]
        self.assertEqual(route["matrix"], [[32]])
        self.assertEqual(route["split"], [32, 0, 0])
        self.assertEqual(route["rows"][0][-1], 0)
        self.assertNotIn("__LAYER_", (self.output / "index.html").read_text())

    def test_invalid_receiver(self):
        self.spec["transfers"] = [dict(task="1", label="Input", size=16, rows=[["role", [0, 2], [[0, 0]]]])]
        with self.assertRaisesRegex(ValueError, "receiver Block"):
            render(self.folder, self.spec, self.output)
