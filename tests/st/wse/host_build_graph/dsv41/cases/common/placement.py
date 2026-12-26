# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent checks of SRAM ownership and native dispatch records."""

import json
import os
from collections import Counter
from pathlib import Path

from simpler_setup.tools.wse.barrier_records import associate, read_records
from simpler_setup.tools.wse.memory_capture import dispatch_files


def remapped_rows(count):
    return tuple(tuple((29 - 7 * block + child) % 30 for block in range(count)) for child in range(4))


def check_endpoint(worker, endpoint, devices, child, core):
    assert (endpoint.child, endpoint.core, endpoint.device_id) == (child, core, devices[child])
    window = worker.device_memory(worker_id=child).get_base_addr(coreid=core)
    assert endpoint.address.identity == window.identity
    assert 0 <= endpoint.address.base - window.base <= window.nbytes - endpoint.nbytes


def _check_groups(path, folders, rows, devices, *, die_group, barrier_count):
    records, _, issues = read_records(path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID"))
    _, rounds = associate(records, issues)
    assert not issues, issues
    if die_group:
        expected = {
            (devices[c], core, pe, b) for c, row in enumerate(rows) for b, core in enumerate(row) for pe in range(4)
        }
        barriers = [item for item in rounds if item["arrivals"][0]["kind"] == "group"]
        assert len(barriers) == barrier_count
        for item in barriers:
            assert item["complete"] and len(item["arrivals"]) == len(expected)
            assert {
                (a["device_id"], a["core_id"], a["pe_id"], a["block_idx"]) for a in item["arrivals"].values()
            } == expected
        return
    children = set()
    for barrier in rounds:
        first = barrier["arrivals"][0]
        if first["kind"] != "group":
            continue
        child = first["chip_rank"]
        children.add(child)
        assert barrier["complete"] and len(barrier["arrivals"]) == len(rows[child])
        for rank, core in enumerate(rows[child]):
            member = barrier["arrivals"][rank]
            assert (member["device_id"], member["core_id"], member["pe_id"], member["block_idx"]) == (
                devices[child],
                core,
                first["group_id"],
                rank,
            )
    assert children == set(range(4))


def check_launches(config, entry, rows, phases, *, group_devices=None, die_group=False, barrier_count=4):
    """Match each block and all four PEs to the requested row, including repeated phases."""
    sync = group_devices is not None and os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1"
    if config.enable_chip_swimlane != 2 and not sync:
        return
    path = Path(config.output_prefix)
    folders = {}
    for file in dispatch_files(path, "dispatch_identity.json"):
        identity = json.loads(file.read_bytes())
        if identity["callable_digest"] == entry.digest.hex():
            folders[file.parent] = identity["chip_rank"]
    if sync:
        _check_groups(path, list(folders), rows, group_devices, die_group=die_group, barrier_count=barrier_count)
    if config.enable_chip_swimlane != 2:
        return
    observed = Counter()
    for folder, child in folders.items():
        records = json.loads((folder / "chip_swimlane_records.json").read_bytes())
        for task in records["tasks"]:
            count = task["block_num"]
            assert task["sync_start"] == (group_devices is not None)
            actual = sorted(
                (e["block_idx"], e["core_id"], e["pe_id"])
                for e in records["pe_records"]
                if e["task_id"] == task["task_id"] and e["kind"] == "KERNEL_BEGIN"
            )
            assert actual == [(b, rows[child][b], pe) for b in range(count) for pe in range(4)]
            observed[child, count] += 1
    assert observed == Counter((child, count) for child in range(4) for count in phases)
