# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise offline dispatch checks without a simulator or captured data."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from capture import read, read_run


class CaptureTest(unittest.TestCase):
    devices = [15, 12, 14, 13]

    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        evidence = {
            "checks": {"output": {"passed": True}},
            "device_ids": self.devices,
            "dispatches": 4,
            "tasks": 4,
            "blocks": 4,
            "tasks_per_device": dict.fromkeys(self.devices, 1),
            "host_submissions": 1,
            "next_level": 1,
            "completion_waits": 1,
        }
        (self.root / "evidence.json").write_text(json.dumps(evidence))
        events = [{"op": op} for op in ("submit", "submit_next_level_group", "wait")]
        (self.root / "measurement.json").write_text(json.dumps({"events": events}))
        self.folders = []
        for rank, device in enumerate(self.devices):
            folder = self.root / "capture" / f"rank{rank}" / "d0"
            folder.mkdir(parents=True)
            self.folders.append(folder)
            identity = {
                "owner_instance_id": "worker",
                "run_id": 1,
                "task_slot": 0,
                "chip_rank": rank,
                "group_index": (rank + 1) % 4,
                "group_size": 4,
            }
            task = {"task_id": "0", "kernel_ids": [104], "block_num": 1}
            launch = {"task_id": 0, "kind": "KERNEL_BEGIN", "block_idx": 0, "core_id": 0, "pe_id": 0}
            trace = {"metadata": {"core_count": 1, "pes_per_core": 1}, "pe_records": [launch]}
            (folder / "dispatch_identity.json").write_text(json.dumps(identity))
            (folder / "wse_sram.json").write_text(json.dumps({"device_id": device}))
            (folder / "deps.json").write_text(json.dumps({"tasks": [task], "edges": []}))
            (folder / "chip_swimlane_records.json").write_text(json.dumps(trace))

    def test_preserves_device_order(self):
        _, ranks = read_run(self.root)
        self.assertEqual([rank["device"] for rank in ranks], self.devices)

    def test_mixed_dispatch_or_invalid_membership(self):
        path = self.folders[2] / "dispatch_identity.json"
        original = read(path)
        for field, value in (
            ("owner_instance_id", "other"),
            ("run_id", 2),
            ("task_slot", 1),
            ("group_size", 5),
            ("group_index", 0),
            ("group_index", 4),
        ):
            with self.subTest(field=field, value=value):
                path.write_text(json.dumps({**original, field: value}))
                with self.assertRaisesRegex(ValueError, field):
                    read_run(self.root)

    def test_swapped_rank_directories(self):
        first, second = self.folders[:2]
        temporary = first.rename(self.root / "swap")
        second.rename(first)
        temporary.rename(second)
        with self.assertRaisesRegex(ValueError, "chip_rank"):
            read_run(self.root)

    def test_mismatched_physical_device(self):
        (self.folders[1] / "wse_sram.json").write_text(json.dumps({"device_id": self.devices[0]}))
        with self.assertRaisesRegex(ValueError, "device_id"):
            read_run(self.root)


if __name__ == "__main__":
    unittest.main()
