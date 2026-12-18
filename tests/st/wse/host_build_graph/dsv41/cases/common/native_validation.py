# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host-only native Tensor collection; no source math."""

import numpy as np
from simpler.task_interface import ArgDirection as D


def check_registration(chip, *, chip_args, core_args, child_count=1):
    assert chip.child_count == child_count
    for name, target, expected in (("Chip", chip, chip_args), ("Core", chip.child(0), core_args)):
        assert target.sig_count == len(expected), (name, target.sig_count, len(expected))
        for slot, direction in enumerate(expected):
            actual = target.sig(slot)
            assert actual == direction, (name, slot, actual, direction)


def check_retrieval_registration(scan):
    # Arena, Q, weights, split pages and candidate header.
    block = [D.INOUT] + [D.IN] * 4
    peers = [D.IN] * 4
    check_registration(
        scan,
        chip_args=block * 30 + peers + [D.SCALAR] * 3,
        core_args=block + peers + [D.SCALAR],
    )


def read(worker, endpoint, dtype, shape):
    host = worker.create_buffer(endpoint.nbytes)
    try:
        worker.copy_from(host, endpoint.address)
        raw = bytes(host.host_view())
    finally:
        worker.release_buffer(host)
    if dtype == "bf16":
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").reshape(shape)
    return np.frombuffer(raw, dtype).copy().reshape(shape)


def verify_full_scan(worker, scan):
    """Verify cache placement and SRAM bounds for a full C1 or C2 scan."""
    ledger = []
    for name in ("split_k", "split_s", "combined_k"):
        binding = scan.outputs[name]
        placement = binding["owner_placement"]
        entries = []
        for logical in range(8):
            endpoint = binding["endpoints"][logical]
            child, core = placement[logical]
            if (endpoint.child, endpoint.core, endpoint.device_id) != (child, core, scan.device_ids[child]):
                raise AssertionError("read-only cache differs from its declared producer placement")
            memory = worker.device_memory(worker_id=child).get_base_addr(coreid=core)
            address, size = endpoint.address.base, endpoint.nbytes
            if address < memory.base or size > memory.nbytes - (address - memory.base):
                raise AssertionError("cache replica exceeds its actual original SRAM owner extent")
            entries.append((logical, child, core, endpoint.device_id, address, size))
        ledger.append(dict(field=name, shape=list(binding["shape"]), owners=tuple(entries), owner_placement=placement))
    return dict(
        cache_ledger=tuple(ledger),
        traffic_ranges=scan.traffic_ranges,
        active_scan_cores_per_device=[30] * 4,
    )


def check_groups(case, final_checks, groups, views, **kwargs):
    """Apply each application check once to just the fields registered for that tag."""
    results = []
    for tag, names in groups.items():
        tensors = {name: views[name] for name in names}
        errors, count = final_checks[tag](case, tensors, **kwargs)
        if not isinstance(errors, list) or not all(isinstance(error, str) for error in errors):
            raise ValueError(f"{tag}: invalid final check errors")
        if not isinstance(count, int) or count <= 0:
            raise ValueError(f"{tag}: invalid final check element count")
        results.append(dict(outputs=list(tensors), check=tag, elements=count, errors=errors))
        assert not errors, "\n".join(errors)
    return results
