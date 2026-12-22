# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Real fixed-writer and prior-publication controls, after a completed invocation."""

from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pytest

from ....common.c1_cache import bind_index_cache, bind_main_cache
from ....common.exchange.native import upload
from ....common.fixed_global_regions import region, reservation
from ....common.tensor_transfer import Endpoint
from ....layers.l2_c2_full.kernels.orchestration import publication
from ...common.layer_outputs import collect
from ...common.native_predecessor import export_layer
from ...common.native_validation import read
from . import application

_MIB = 1024**2


def reject_replay_writes(binding, prepared):
    """An ordinary writer must fail before its first copy, even at unchanged addresses."""
    worker = binding.worker
    cache = binding.outputs.get("index_cache", binding.stages["index_cache"])
    data = {}
    for name in ("split_k", "split_s", "combined_k"):
        view = cache[name]
        data[name] = read(worker, view["endpoints"][0], "u1", view["shape"])
    first = prepared.scan.arenas[0, 0]
    workspace = prepared.attention["allocations"][0][0]
    sites = [
        first.address,
        workspace + 8256,
        workspace + (workspace.nbytes - 1024),
        cache["split_pages"]["addresses"][0],
        binding.stages["main_cache"]["pages"]["addresses"][0],
    ]
    for key, frame in prepared.scan.frames.items():
        if "cache" in frame.slots:
            sites.append(prepared.scan.arenas[key].address + frame.offset("cache"))
            break
    for key, frame in prepared.scan.frames.items():
        if frame.flags & 2 and frame.count % 32:
            words = frame.capacity + 32
            index = ((2 * words + 511) // 512 + 2 * ((4 * words + 511) // 512)) * 512
            sites.append(prepared.scan.arenas[key].address + frame.offset("scratch") + index + 4 * frame.count)
            break
    sites.append(prepared.scan.output_addresses["selected_positions"][0].address + 2048)
    for name in ("window", "query"):
        sites.append(binding.stages["front"].outputs[name][0].address)
    for name in ("scan_weights", "scan_q"):
        source = prepared.producer.index.scan_inputs[name]
        for key in (min(source), max(source)):
            ep = source[key]
            home = worker.device_memory(worker_id=ep.child).get_base_addr(coreid=ep.core)
            sites.extend((ep.address, home + (ep.address.base - home.base)))
    safe = dict(
        split_k=64 * _MIB, split_s=72 * _MIB, combined_k=80 * _MIB, split_pages=88 * _MIB, combined_pages=89 * _MIB
    )
    placement = {i: (1, 20 + i) for i in range(8)}
    options = dict(owners=range(8), device_ids=binding.device_ids)
    bind_index_cache(
        worker,
        cache["split_table"],
        cache["combined_table"],
        owner_placement=placement,
        offsets=safe,
        initial=data,
        **options,
    )
    placement[7] = (0, 0)
    with patch.object(worker, "copy_to", side_effect=AssertionError("overlapping writer reached H2D")):
        for field, raw in data.items():
            changed = raw.copy()
            changed.flat[0] ^= np.uint8(1)
            with pytest.raises(ValueError, match="overlaps retained"):
                bind_index_cache(
                    worker,
                    cache["split_table"],
                    cache["combined_table"],
                    owners=(0,),
                    owner_placement={0: (0, 0)},
                    offsets=application.program.edge.CACHE_OFFSETS,
                    initial={**data, field: changed},
                    device_ids=binding.device_ids,
                )
        for name in safe:
            offsets = dict(safe, **{name: application.program.edge.CACHE_OFFSETS[name]})
            with pytest.raises(ValueError, match=f"overlaps retained {name}"):
                bind_index_cache(
                    worker,
                    cache["split_table"],
                    cache["combined_table"],
                    owner_placement=placement,
                    offsets=offsets,
                    initial=data,
                    **options,
                )
        for address in sites:
            with pytest.raises(ValueError, match="overlaps retained"):
                upload(worker, address, b"\x01")


def _writer(binding, home, offset, pool, table):
    return bind_main_cache(
        binding.worker,
        pool,
        table,
        owners=(0,),
        offset=offset,
        page_offset=96 * _MIB,
        owner_placement={0: (home, 29)},
        device_ids=binding.device_ids,
    )


def reject_bad_sources(binding, root, export):
    """Keep the original numeric input and change only the physical source."""
    worker = binding.worker
    split = binding.outputs["index_cache"]["split_pages"]["endpoints"][0]
    fields = export["fields"]
    (combined,) = fields["combined_pages"]["endpoints"]
    assert split.address.base != combined.address.base
    assert read(worker, split, "u1", (4,)).tobytes() == read(worker, combined, "u1", (4,)).tobytes()
    bad = dict(fields, combined_pages=dict(fields["combined_pages"], endpoints=(split,)))
    with patch.object(worker, "copy_from", side_effect=AssertionError("wrong terminal reached readback")):
        with pytest.raises(ValueError, match="combined_pages.*source address"):
            collect(worker, binding, export["expected"], specs=bad)
        with pytest.raises(ValueError, match="combined_pages.*source address"):
            export_layer(binding, root, **dict(export, fields=bad))
        with pytest.raises(ValueError, match="case and layer differ"):
            export_layer(binding, root, **dict(export, layer=3))
    edge = binding.stages["scan_attention"]
    assert edge.receipt is None and not root.exists()
    with (
        patch.object(publication, "prepare_acceptance", side_effect=ValueError("rejected prepared archive")),
        pytest.raises(ValueError, match="rejected prepared archive"),
    ):
        export_layer(binding, root, **export)
    assert edge.receipt is None and not root.exists()


def reject_bad_successor(binding, deploy, inputs, built, work, devices, config):
    """Reject corrupted leases at the real L3 entry, leaving the successful loan usable."""
    worker = binding.worker
    native = inputs.incoming["resident"]

    def attempt():
        deploy(
            worker,
            inputs,
            built=built,
            build_dir=work / "build",
            device_ids=devices,
            config=config,
            global_offset=binding.next_global_offset,
        )

    with (
        patch.object(worker, "submit", side_effect=AssertionError("rejected loan submitted")),
        patch.object(worker, "copy_to", side_effect=AssertionError("rejected loan wrote memory")),
    ):
        for mutation in (
            dict(selection_run_id="other", pool_run_id="other"),
            dict(selection_sources=native["selection_sources"][::-1]),
            dict(lease=object()),
        ):
            with (
                patch.dict(inputs.incoming, resident=dict(native, **mutation)),
                pytest.raises(ValueError, match="lease"),
            ):
                attempt()
        # L3 now allocates each role dynamically. Protect the exact first destination
        # while the allocator returns it, before storage.allocated checks the claim.
        memory_type = type(worker.device_memory(worker_id=0))
        allocate = memory_type.alloc_local
        with ExitStack() as claims:

            def protect(memory, *args, **kwargs):
                addresses = allocate(memory, *args, **kwargs)
                claims.enter_context(reservation(worker, [region("protected L3 workspace", addresses[0], 128)]))
                return addresses

            with (
                patch.object(memory_type, "alloc_local", protect),
                pytest.raises(ValueError, match="overlaps retained"),
            ):
                attempt()
    native["lease"].verify(worker, native)


def reject_bad_receipts(binding, accepted, foreign):
    issue = application.program.resident_outputs
    edge = binding.stages["scan_attention"]
    for change in ("id", "owner", "address", "layer", "backing", "byte_digest", "comparison", "basis"):
        bad = deepcopy(accepted)
        entry = bad["outputs"]["selected_positions"]["owners"][0]
        if change == "id":
            bad["run_id"] = uuid4().hex
        elif change == "owner":
            entry["core"] = (entry["core"] + 1) % 30
        elif change == "address":
            entry["address"] += 128
        elif change == "layer":
            bad["layer"] = 14
        elif change == "backing":
            entry["backing_identity"] += ".other"
        elif change == "byte_digest":
            entry["sha256"] = "0" * 64
        elif change == "basis":
            bad["index_cache_basis"] = "other"
        else:
            bad["comparisons"]["weights"]["passed"] = False
        with pytest.raises(ValueError, match="acceptance"):
            issue(binding, acceptance=bad)
        assert edge.exported is None
    with patch.object(edge, "submitted", foreign), pytest.raises(ValueError, match="generation"):
        issue(binding, acceptance=accepted)
    with (
        patch.object(binding, "runs", [*binding.runs[:-1], foreign]),
        pytest.raises(ValueError, match="generation"),
    ):
        issue(binding, acceptance=accepted)


def retained(binding, manifest, native, foreign):
    pool = binding.outputs["main_cache"]["pool"]
    worker = binding.worker
    endpoint = Endpoint(pool["addresses"][0], pool["nbytes"], 0, 0, binding.device_ids[0])
    current = read(worker, endpoint, "u1", pool["shape"])
    changed = current.copy()
    changed[128, 0] ^= np.uint8(1)
    table = binding.outputs["main_cache"]["table"]
    offset = pool["global_offset"]
    with patch.object(worker, "copy_to", side_effect=AssertionError("retained GM was overwritten")):
        for home in range(4):
            for start in (offset, offset - 64, offset + pool["nbytes"] - 64):
                with pytest.raises(ValueError, match="overlaps retained"):
                    _writer(binding, home, start, changed, table)
        with pytest.raises(ValueError, match="overlaps retained"):
            upload(worker, native["selection_sources"][0].address, b"\x00")
    with pytest.raises(ValueError, match="acceptance"):
        application.program.resident_outputs(binding, acceptance=manifest)
    lease = native["lease"]
    for mutation in (
        dict(selection_run_id="other"),
        dict(pool_run_id="other"),
        dict(selection_run_id="other", pool_run_id="other"),
        dict(completion=foreign),
        dict(selection_sources=native["selection_sources"][::-1]),
        dict(table=table ^ np.uint32(1)),
        dict(lease=object()),
    ):
        with pytest.raises(ValueError, match="lease"):
            lease.verify(worker, dict(native, **mutation))
    _writer(binding, 1, offset - len(current) * 320, current, table)
    _writer(binding, 3, offset + pool["nbytes"], current, table)
    np.testing.assert_array_equal(read(worker, endpoint, "u1", pool["shape"]), current)
    lease.verify(worker, native)


def reuse_released_pool(binding):
    base = binding.outputs["main_cache"]["pool"]["global_offset"]
    _writer(binding, 2, base, np.zeros((1, 320), dtype="u1"), np.zeros(1, dtype="<u4"))
