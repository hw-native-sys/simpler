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
import struct
from collections import Counter
from pathlib import Path

from simpler_setup.tools.wse.barrier_records import associate, read_records
from simpler_setup.tools.wse.memory_capture import dispatch_files

from .task_barrier import check_domain_fences

PEER = struct.Struct("<QQQIIII")


def remapped_rows(count):
    return tuple(tuple((29 - 7 * block + child) % 30 for block in range(count)) for child in range(4))


def check_endpoint(worker, endpoint, devices, child, core):
    assert (endpoint.child, endpoint.core, endpoint.device_id) == (child, core, devices[child])
    window = worker.device_memory(worker_id=child).get_base_addr(coreid=core)
    assert endpoint.address.identity == window.identity
    assert 0 <= endpoint.address.base - window.base <= window.nbytes - endpoint.nbytes


def check_arenas(deployment, rows, members, *, offset=16 * 1024 * 1024):
    """Check the physical SRAM address and serialized peer entry of each logical rank."""
    slots = [0] * 4
    assert len(members) == len(deployment.addresses) == len(deployment.placement)
    for rank, member in enumerate(members):
        child = member % 4
        block = slots[child]
        slots[child] += 1
        core = rows[child][block]
        assert deployment.ranks[child][block] == rank
        assert deployment.placement[rank] == (child, core)
        memory = deployment.worker.device_memory(worker_id=child)
        window = memory.get_base_addr(coreid=core)
        address = deployment.addresses[rank]
        assert address == window + offset
        for payload in deployment.binding.payloads:
            base, _, size, device, physical, visible, reserved = PEER.unpack_from(payload, PEER.size * rank)
            assert visible == 1 and reserved == 0
            assert (base, device, physical) == (address.base, deployment.device_ids[child], core)
            assert 0 < size <= window.nbytes - offset
    assert slots == list(map(len, rows))


def _check_groups(path, folders, rows, devices, fences):
    records, _, issues = read_records(path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID"))
    kernels, rounds = associate(records, issues)
    assert not issues, issues
    check_domain_fences(kernels, rounds)
    children = set()
    domains = 0
    for barrier in rounds:
        first = barrier["arrivals"][0]
        if first["kind"] != "group":
            continue
        if first["group_id"] == 7 and first["group_device_count"] > 1:
            domains += 1
            assert barrier["complete"] and len(barrier["arrivals"]) == len(devices)
            for rank, device in enumerate(devices):
                member = barrier["arrivals"][rank]
                assert (member["device_id"], member["core_id"], member["pe_id"], member["block_idx"]) == (
                    device,
                    0,
                    0,
                    0,
                )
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
    assert domains == fences


def check_launches(config, entry, rows, phases, *, group_devices=None, fences=0, task_order=None):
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
        _check_groups(path, list(folders), rows, group_devices, fences)
    if config.enable_chip_swimlane != 2:
        return
    observed = Counter()
    for folder, child in folders.items():
        records = json.loads((folder / "chip_swimlane_records.json").read_bytes())
        if task_order is not None:
            assert tuple(task["block_num"] for task in records["tasks"]) == task_order
            for previous, current in zip(records["tasks"], records["tasks"][1:]):
                assert previous["task_id"] in current["waits"]
        for task in records["tasks"]:
            count = task["block_num"]
            fence = fences and count == 1
            assert task["sync_start"] == (group_devices is not None and not fence)
            actual = sorted(
                (e["block_idx"], e["core_id"], e["pe_id"])
                for e in records["pe_records"]
                if e["task_id"] == task["task_id"] and e["kind"] == "KERNEL_BEGIN"
            )
            if fence:
                assert actual == [(0, 0, 0)]
            else:
                assert actual == [(b, rows[child][b], pe) for b in range(count) for pe in range(4)]
            observed[child, count] += 1
    assert observed == Counter((child, count) for child in range(4) for count in [*phases, *([1] * fences)])
