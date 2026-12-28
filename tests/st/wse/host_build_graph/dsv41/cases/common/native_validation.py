# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host-only native Tensor collection; no source math."""

import json
import struct
from unittest.mock import patch

import numpy as np
from simpler.task_interface import CallConfig

from ...common.exchange.native import upload
from ...common.fixed_global_regions import native_span
from ...common.tensor_transfer import Endpoint
from ...common.topology import LI_GROUPS


def check_cache_readers(worker, regions):
    """The participating writer must reject both boundaries before copy_to."""
    with patch.object(worker, "copy_to", side_effect=AssertionError("write reached a held cache")):
        for address, size in regions:
            for target in (address, address + (size - 1)):
                try:
                    upload(worker, target, b"\x01")
                except ValueError as error:
                    assert "reader" in str(error)
                else:
                    raise AssertionError("write admitted during cache read")


def check_registration(chip, *, chip_args, core_args):
    assert chip.child_count == 1
    for name, target, expected in (("Chip", chip, chip_args), ("Core", chip.child(0), core_args)):
        assert target.sig_count == len(expected), (name, target.sig_count, len(expected))
        for slot, direction in enumerate(expected):
            actual = target.sig(slot)
            assert actual == direction, (name, slot, actual, direction)


def read(worker, endpoint, dtype, shape, *, capture=None):
    host = worker.create_buffer(endpoint.nbytes)
    try:
        worker.copy_from(host, endpoint.address)
        raw = bytes(host.host_view())
    finally:
        worker.release_buffer(host)
    if capture is not None:
        capture.append(raw)
    if dtype == "bf16":
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").reshape(shape)
    return np.frombuffer(raw, dtype).copy().reshape(shape)


def verify_scan_sources(worker, scan, replicas=None):
    """Read the actual K/S endpoint tables. A nonlocal read must resolve to the same complete producer pair."""
    count = 0
    for key, arena in scan.arenas.items():
        prefix = read(worker, arena.slice(0, 16), "<u4", (4,))
        assert tuple(prefix[:2]) == key
        active = int(prefix[2]) & 1
        assert bool(active) == (key in scan.cache_sources)
        if not active:
            continue
        control = read(worker, arena.slice(0, 128), "<u4", (32,))
        offset = int(control[13])
        assert int(control[6]) > 0 and offset % 8 == 0
        raw = read(worker, arena.slice(offset, 80), "u1", (80,)).tobytes()
        pair = scan.cache_sources[key]
        assert len(pair) == 2 and (pair[0].child, pair[0].core) == (pair[1].child, pair[1].core)
        for i, name in enumerate(("split_k", "split_s")):
            source = pair[i]
            assert struct.unpack_from("<QQQIIII", raw, 40 * i) == (
                source.base,
                0,
                source.nbytes,
                source.device,
                source.core,
                1,
                0,
            )
            assert source.nbytes == int(control[11]) * (64 if i == 0 else 4)
            assert source.contiguous and source.device == scan.device_ids[source.child]
            if replicas is not None:
                endpoints = replicas[name]["endpoints"]
                matches = [
                    rank
                    for rank, ep in endpoints.items()
                    if (ep.address.base, ep.nbytes, ep.device_id, ep.core, ep.address.identity)
                    == (source.base, source.nbytes, source.device, source.core, source.tensor.buffer.identity)
                ]
                assert len(matches) == 1
                if i == 0:
                    rank = matches[0]
                else:
                    assert rank == matches[0]
                local = [(ep.child, ep.core) for ep in endpoints.values()]
                if (arena.child, arena.core) in local:
                    assert (source.child, source.core) == (arena.child, arena.core)
            count += 1
    return count


def _ordered_blocks(worker, tensor, arena, visible):
    address, size = native_span(tensor)
    home = worker.device_memory(worker_id=arena.child).get_base_addr(coreid=arena.core)
    assert size == 8196
    ep = Endpoint(home + (address - home.base), size, arena.child, arena.core, arena.device_id)
    header = read(worker, ep, "<i4", (2049,))
    n = int(header[0])
    assert 0 <= n <= min(2048, (visible + 7) // 8)
    ids = tuple(map(int, header[1 : 1 + n]))
    assert len(set(ids)) == n and all(0 <= x < (visible + 7) // 8 for x in ids)
    return ids


def _scan_communication(roles):
    # A rescan can allocate its entire directory and synchronize all stripes
    # even when this invocation's ordered candidate header has no entries.
    for token in range(8):
        members = [r for r in roles if r["token"] == token]
        assert sorted(r["stripe"] for r in members) == list(range(15))
        (merge,) = (r for r in members if r["merge"])
        senders = [r for r in members if r["summary_sender"]]
        entries = sum(r["summary_entry"] for r in members)
        assert all(r["gather_barrier"] == bool(entries) for r in members)
        assert all(r["summary_entry"] for r in senders)
        merge.update(
            summary_receiver=bool(senders),
            summary_entries=entries,
            summary_directory_bytes=40 * entries,
            summary_received_bytes=sum(r["summary_bytes"] for r in senders),
        )


def scan_roles(worker, scan):
    """Count actual producers and verify C2 selection delivery destinations."""
    roles = []
    selection_deliveries = []
    ordered = {}
    (device,) = scan.device_ids
    args = scan.task_args
    keys = tuple((token, stripe) for token in range(8) for stripe in range(15))
    assert args.tensor_count() == 5 * len(keys)
    c2 = "selection_fa" in scan.outputs and any(not (frame.flags & 8) for frame in scan.frames.values())
    for block, key in enumerate(keys):
        arena = scan.arenas[key]
        token, stripe, flags, visible = map(int, read(worker, arena.slice(0, 16), "<u4", (4,)))
        assert (token, stripe) == key and args.tensor(5 * block) == arena.tensor()
        if flags & 16:
            ids = _ordered_blocks(worker, args.tensor(5 * block + 4), arena, visible)
            assert ordered.setdefault(token, ids) == ids
        else:
            ids = range((visible + 7) // 8)
        span = ids[len(ids) * stripe // 15 : len(ids) * (stripe + 1) // 15]
        count = sum(min(8, visible - 8 * i) for i in span)
        if not flags & 16:
            assert bool(flags & 1) == bool(count)
        sender = bool(count and not flags & 2)
        broadcast = bool(flags & 2048)
        header_sites = {
            (ep.child, ep.core) for (t, _, _), ep in scan.outputs.get("selection_fa", {}).items() if t == token
        }
        if flags & 8:
            assert len(header_sites) == 10
            assert broadcast == ((arena.child, arena.core) in header_sites and not flags & 2)
            assert bool(flags & 4096) == ("cand_pool" in scan.outputs and not flags & 2)
        destination_bytes = 0
        if c2 and flags & 2048:
            control = read(worker, arena.slice(0, 128), "<u4", (32,))
            offset = int(control[21]) + (40 if flags & 2 and flags & 64 else 0)
            raw = read(worker, arena.slice(offset, 80), "u1", (80,)).tobytes()
            destination = struct.unpack_from("<QQQIIII", raw, 0)
            source = struct.unpack_from("<QQQIIII", raw, 40)
            root = scan.output_addresses["selected_positions"][LI_GROUPS[token][0]]
            live = 4 * (int(read(worker, root.slice(0, 4), "<u4", (1,))[0]) + 1)
            expected = {
                (ep.address.base, live, ep.device_id, ep.core)
                for (t, _, _), ep in scan.outputs["selection_fa"].items()
                if t == token
            }
            assert (destination[0], destination[2], destination[3], destination[4]) in expected
            assert source[0] == root.address.base and source[2] == live
            assert (source[3], source[4]) == (root.device_id, root.core)
            selection_deliveries.append(
                dict(
                    token=token,
                    mover=(device, arena.core),
                    receiver=(destination[3], destination[4]),
                    bytes=destination[2],
                )
            )
            destination_bytes = destination[2]
        actual_receiver = (arena.child, arena.core) in header_sites if c2 else bool(broadcast)
        payload = 6 * (min(count, 512) + (len(span) if flags & 1024 else 0)) if sender else 0
        roles.append(
            dict(
                device=device,
                core=arena.core,
                token=token,
                stripe=stripe,
                rows=count,
                scoring=bool(count),
                merge=bool(flags & 2),
                root=bool(flags & 4),
                remote_cache=bool(count and not flags & 128),
                summary_sender=sender,
                summary_receiver=False,
                summary_entry=bool((flags & 1 or flags & 16 and flags & 32) and not flags & 2),
                summary_entries=0,
                summary_directory_bytes=0,
                summary_bytes=payload,
                summary_received_bytes=0,
                header_sender=bool(flags & 2 and flags & 64),
                header_receiver=bool(flags & 4 and flags & 64),
                header_bytes=4 * (1 + min(visible, 512)) if flags & 2 and flags & 64 else 0,
                selection_sender=bool(flags & 2) if flags & 8 else bool(flags & 2048),
                selection_receiver=actual_receiver,
                selection_bytes=(
                    destination_bytes if c2 and actual_receiver else 4 * (1 + min(visible, 512)) if broadcast else 0
                ),
                selection_barrier=True if c2 else bool(flags & 8),
                control_only=not (count or flags & 6 or broadcast or flags & 4096),
                gather_barrier=bool(flags & 32),
                header_barrier=bool(flags & 64),
            )
        )
        if "cand_pool" in scan.outputs:
            roles[-1]["candidate_bytes"] = 4 * (1 + min((visible + 7) // 8, 2048)) if flags & 4096 else 0
    _scan_communication(roles)
    counts = {}
    for name in (
        "scoring",
        "merge",
        "root",
        "remote_cache",
        "summary_sender",
        "summary_receiver",
        "summary_entries",
        "summary_directory_bytes",
        "summary_bytes",
        "summary_received_bytes",
        "selection_sender",
        "selection_receiver",
        "selection_bytes",
        "selection_barrier",
        "header_bytes",
        "header_sender",
        "header_receiver",
        "control_only",
        "gather_barrier",
        "header_barrier",
        *(("candidate_bytes",) if "cand_pool" in scan.outputs else ()),
    ):
        counts[name] = [sum(r[name] for r in roles if r["device"] == d) for d in scan.device_ids]
    if c2:
        expected = {(token, ep.device_id, ep.core) for (token, _, _), ep in scan.outputs["selection_fa"].items()}
        actual = {(row["token"], *row["receiver"]) for row in selection_deliveries}
        assert len(selection_deliveries) == 80 and actual == expected
        for name in ("selection_receiver", "selection_bytes", "selection_mover", "selection_moved_bytes"):
            counts[name] = [0] * len(scan.device_ids)
        for row in selection_deliveries:
            receiver = scan.device_ids.index(row["receiver"][0])
            mover = scan.device_ids.index(row["mover"][0])
            counts["selection_receiver"][receiver] += 1
            counts["selection_bytes"][receiver] += row["bytes"]
            counts["selection_mover"][mover] += 1
            counts["selection_moved_bytes"][mover] += row["bytes"]
    return dict(
        launched_scan_cores_per_device=[sum(r["device"] == d for r in roles) for d in scan.device_ids],
        scan_roles_per_device=counts,
        scan_roles=roles,
        selection_deliveries=selection_deliveries,
    )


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
        actual_cache_endpoints=verify_scan_sources(worker, scan, scan.outputs),
        traffic_ranges=scan.traffic_ranges,
        **scan_roles(worker, scan),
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


def run_indexer_binding(worker, implementation, binding, tmp_path):
    registration = implementation.build(build_dir=tmp_path / "build").register(binding)
    config = CallConfig()
    config.enable_dep_gen = True
    config.output_prefix = str(tmp_path / "capture")
    run = registration.launch(binding, config)
    registration.wait(run, timeout=180)
    registration.retire(run)
    return json.loads((tmp_path / "capture/calendar.json").read_text())


def bound_scan_inputs(worker, inputs, devices):
    """Publish independent read-only cache images before the scan prepares."""
    from ...common.c1_cache import bind_index_cache, bind_main_cache  # noqa: PLC0415

    initial = inputs["read_only_cache"]
    cache = bind_main_cache(
        worker, initial["pool"], inputs["table"], owners=range(8), offset=0, page_offset=0x3000000, device_ids=devices
    )
    pages = bind_index_cache(
        worker,
        *inputs["history"][:2],
        owners=range(8),
        device_ids=devices,
        initial=initial,
        offsets=dict(
            split_k=0x1000000,
            split_s=0x2000000,
            combined_k=0x2100000,
            split_pages=0x3001000,
            combined_pages=0x3002000,
        ),
    )
    return dict(inputs, main_cache=cache, index_cache=pages)


def check_retrieval(worker, scan, golden, inputs):
    views = {}
    weight_ref = golden.reference(inputs)["scan_weights"]
    for name, endpoints in scan.output_addresses.items():
        if endpoints:
            dtype = "bf16" if name in ("scan_scores", "scan_weights") else "<i4"
            views[name] = {owner: read(worker, endpoint, dtype, (1, -1)) for owner, endpoint in endpoints.items()}
    for owner, weight in views.get("scan_weights", {}).items():
        np.testing.assert_array_equal(weight, weight_ref[owner])
    errors, count = golden.selection_reference(inputs, views)
    assert count > 0 and not errors, "\n".join(errors)
    return views
