# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host-only native Tensor collection and executed route checks; no source math."""

import struct

import numpy as np
from simpler.task_interface import ArgDirection as D


def check_registration(chip, *, chip_args, core_args):
    assert chip.child_count == 1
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
        raw = bytes(host.shm.buf)
    finally:
        worker.release_buffer(host)
    if dtype == "bf16":
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").reshape(shape)
    return np.frombuffer(raw, dtype).copy().reshape(shape)


def verify_full_scan(worker, scan):
    """Verify executed reads and source cache placement for a full C1 or C2 scan."""
    checked = {
        "local_key": 0,
        "foreign_key": 0,
        "local_scale": 0,
        "foreign_scale": 0,
    }
    for kind, endpoint, token, table, pitch in scan.observations:
        data = read(worker, endpoint, "u1", (endpoint.nbytes,))
        source_sram, published, extent, device, core = struct.unpack_from("<QQQII", table, 32 * token)
        for pe in range(4):
            values = struct.unpack_from("<5Q4I", data, (8 * pe + token) * 56)
            if not any(values):
                continue
            (
                sram,
                size,
                relative,
                address,
                count,
                source_device,
                source_core,
                consumer_device,
                foreign,
            ) = values
            remote = int(device != endpoint.device_id)
            if (
                (sram, size, source_device, source_core, consumer_device, foreign)
                != (source_sram, extent, device, core, endpoint.device_id, remote)
                or count != pitch
                or relative % pitch
                or relative + count > extent
                or address != (published if remote else source_sram) + relative
            ):
                raise AssertionError("scan read differs from its actual original cache-owner endpoint")
            checked[("foreign_" if remote else "local_") + kind] += 1
    if not any(checked.values()):
        raise AssertionError("scan did not execute source cache reads")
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
        routes=checked,
        cache_ledger=tuple(ledger),
        traffic_ranges=scan.traffic_ranges,
        active_scan_cores_per_device=[30] * 4,
    )


def peer_routes(worker, binding, members):
    evidence = []
    for rank, endpoint in binding.observations.items():
        if rank >= members:
            continue
        raw = read(worker, endpoint, "u1", (endpoint.nbytes,)).tobytes()
        observed = 0
        child = rank % 4
        table = binding.peers.payloads[child]
        for pe in range(4):
            for source in range(members):
                values = struct.unpack_from("<QQQQQIIII", raw, (pe * members + source) * 56)
                if not any(values):
                    continue
                base, extent, relative, address, count, device, core, consumer, foreign = values
                sram, published, size, source_device, source_core = struct.unpack_from("<QQQII", table, source * 32)
                assert (base, extent, device, core, consumer) == (
                    sram,
                    size,
                    source_device,
                    source_core,
                    binding.device_ids[child],
                )
                assert count == 128 and relative + count <= extent
                assert foreign == int(device != consumer)
                assert address == (published if foreign else sram) + relative
                observed += 1
        assert observed > 0
        evidence.append(dict(rank=rank, records=observed))
    return evidence


ROUTE = np.dtype(
    [
        ("source_base", "<u8"),
        ("extent", "<u8"),
        ("relative", "<u8"),
        ("address", "<u8"),
        ("bytes", "<u8"),
        ("source_device", "<u4"),
        ("source_core", "<u4"),
        ("consumer_device", "<u4"),
        ("foreign", "<u4"),
    ]
)


def compressor_routes(deployment, layout, offsets):
    """Validate one read record per phase, PE and source against the physical endpoint table."""
    from ...common.tensor_transfer import Endpoint  # noqa: PLC0415

    table_bytes = 4 * 80 * ROUTE.itemsize
    assert list(offsets) == [layout.OBS + i * table_bytes for i in range(len(offsets))]
    tables = np.empty((len(offsets), 80, 4, 80), dtype=ROUTE)
    for rank, address in enumerate(deployment.addresses):
        child, core = deployment.placement[rank]
        device = deployment.device_ids[child]
        endpoint = Endpoint(address + layout.OBS, len(offsets) * table_bytes, child, core, device)
        records = read(deployment.worker, endpoint, ROUTE, (len(offsets), 4, 80))
        tables[:, rank] = records
        for phase, pe, source in zip(*np.nonzero(records["bytes"]), strict=True):
            record = records[phase, pe, source]
            source_child, source_core = deployment.placement[source]
            source_device = deployment.device_ids[source_child]
            remote = source_device != device
            sram = deployment.addresses[source]
            base = deployment.binding.publications[source][child] if remote else sram
            assert record["source_base"] == sram.base
            assert record["source_core"] == source_core
            assert record["source_device"] == source_device
            assert record["consumer_device"] == device
            assert bool(record["foreign"]) == remote
            assert record["extent"] == layout.ARENA
            assert int(record["relative"]) + int(record["bytes"]) <= layout.ARENA
            assert record["address"] == base.base + int(record["relative"])
    foreign = np.count_nonzero(tables["foreign"])
    local = np.count_nonzero(tables["bytes"]) - foreign
    assert local and foreign
    return tables, dict(local_observations=local, foreign_observations=foreign)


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
