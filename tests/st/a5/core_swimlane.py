# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Joint and single-collector checks shared by both A5 runtimes."""

import json
import struct
from collections import Counter

from simpler_setup.runtime_builder import RuntimeBuilder
from simpler_setup.tools._core_swimlane_convert import (
    TAIL_MARK,
    TASK_BASE,
    TASK_MASK,
    export_records,
    read_capture_metadata,
)


def scalar_mark_ids(samples):
    return [(word >> 16) & 0xFFF for (word,) in struct.iter_unpack("<I", samples) if word >> 28 == 0]


def check_exported_intervals(path, chip_tasks, runtime):
    decoder = RuntimeBuilder("a5").get_binaries(runtime).host_path
    directory = path.parent / "records"
    assert export_records(path, directory, decoder) > 0
    expected = Counter((worker, reg, str(token)) for worker, token, reg, *_ in chip_tasks)
    observed = Counter()
    for record in directory.glob("ide_core_*.swimlane.json"):
        doc = json.loads(record.read_bytes())
        meta = doc["metadata"]
        worker = meta["worker_id"]
        if worker is None:
            continue
        intervals = [row for segment in doc["segments"] for row in segment["events"]["task_intervals"]]
        assert meta["task_match"] == {"status": "complete", "matched": len(intervals), "expected": len(intervals)}
        for start, stop, reg, token in intervals:
            assert int(start) < int(stop)
            observed[worker, reg, token] += 1
    assert observed == expected


def check_core_only(path, runtime, expected_count):
    capture = read_capture_metadata(path)
    assert capture["capture_complete"]
    decoder = RuntimeBuilder("a5").get_binaries(runtime).host_path
    directory = path.parent / "records"
    assert export_records(path, directory, decoder) > 0
    count = 0
    with path.open("rb") as raw:
        for core in capture["cores"]:
            samples = raw.read(core["raw_bytes"])
            if core["worker_id"] is None:
                continue
            assert core["task_marks"] is True
            marks = [m for m in scalar_mark_ids(samples) if TASK_BASE <= m <= TASK_BASE + TASK_MASK]
            record = directory / f"ide_core_{core['physical_core_id']}.swimlane.json"
            doc = json.loads(record.read_bytes())
            assert doc["metadata"]["task_match"]["status"] == "unavailable"
            ids = []
            for segment in doc["segments"]:
                events = segment["events"]
                assert "task_intervals" not in events
                assert all(pipe != 0 or mark != TAIL_MARK for pipe, _, mark in events["marks"])
                for start, end, low in events["local_task_intervals"]:
                    assert int(start) < int(end)
                    ids.append(low)
            assert marks == [TASK_BASE | low for low in ids for _ in range(2)]
            assert ids == [i & TASK_MASK for i in range(1, len(ids) + 1)]
            count += len(ids)
    assert count == expected_count
