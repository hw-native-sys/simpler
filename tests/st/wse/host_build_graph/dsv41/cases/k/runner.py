# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.k import pipeline_case
from tests.st.wse.host_build_graph.dsv41.common import c1_cache
from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as storage
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Edge, Endpoint
from tests.st.wse.host_build_graph.dsv41.common.topology import physical_core_id, region_owner
from tests.st.wse.host_build_graph.dsv41.operators.k import program


def _profile(profile):
    profile = Path(profile or os.environ["DSV41_PROFILE"])
    manifest = json.loads(profile.read_text())
    RuntimeBuilder._LIB_DIR = Path(manifest["lib_dir"])
    return manifest


def compare_exact(actual, expected, *, exact=False):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert exact
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    np.testing.assert_array_equal(actual, expected)


def _binding_mode(worker, inputs, mode, memories, *, device_ids=(0,)):
    """Keep the original pipeline operands; adapt only resident binding/ready edges."""

    if len(memories) != 1 or len(device_ids) != 1:
        raise ValueError("K runner requires single-Device L2 memory")
    memory, device = memories[0], device_ids[0]
    prepared = dict(inputs)
    producer = None
    cache = None
    members = (5, 31, 62, 93, 17, 44, 75, 106)
    prepared.update(k_members=members, k_owner=62, kernel_id=4)
    if mode in ("external", "external_143", "local", "prefix"):
        bindings = {}
        for rank, owner in enumerate(members):
            reticle, local = (rank % 4, 20 + rank // 4) if mode.startswith("external") else (0, 10 + rank)
            core = physical_core_id(region_owner(reticle, local))
            if mode == "external_143" and rank == 0:
                core = 143
            payload = np.pad(
                inputs["x"][:, rank * 64 : (rank + 1) * 64], ((0, 128 - len(inputs["x"])), (0, 0))
            ).tobytes()
            if mode == "prefix":
                payload = payload[: 128 * len(inputs["x"])]
            address = memory.get_base_addr(coreid=core) + 0x900000
            endpoint = Endpoint(address, len(payload), 0, core, device)
            upload(worker, address, payload)
            bindings[owner] = endpoint
        prepared["input_bindings"] = bindings
    elif mode == "latent":
        payload = np.ascontiguousarray(inputs["x"]).tobytes()

        def site(owner):
            core = physical_core_id(owner)
            address = memory.get_base_addr(coreid=core) + 0x900000
            return Endpoint(address, len(payload), 0, core, device)

        source, destination = site(50), site(80)
        upload(worker, source.address, payload)
        producer = (Edge(source, destination),)
        prepared["latent_source"] = dict(
            dtype="bf16", rows=8, cols=512, owner=80, endpoint=destination, ready_after_task=0
        )
    elif mode == "cache":
        owners = (7, 30, 63, 90)
        placement = {owner: (0, physical_core_id(region_owner(reticle, 12))) for reticle, owner in enumerate(owners)}
        initial = dict(
            split_k=np.full((256, 64), 0xA5, "u1"),
            split_s=np.full((256, 4), 0xA5, "u1"),
            combined_k=np.full((32, 544), 0xA5, "u1"),
        )
        cache = c1_cache.bind_index_cache(
            worker,
            np.array([1, 0], "<u4"),
            np.array([0, 1], "<u4"),
            owners=owners,
            offsets=dict(
                split_k=0x800000, split_s=0x810000, combined_k=0x820000, split_pages=0x830000, combined_pages=0x830100
            ),
            initial=initial,
            owner_placement=placement,
            device_ids=device_ids,
        )
        prepared.update(index_cache=cache, start=124)
    else:
        raise ValueError("unknown whole-operator native binding mode")
    return prepared, producer, cache


def _check_external_reads(worker, binding, sources, mode):
    """Test in-flight guards, exact exchange coverage and the actual input addresses."""
    plan = binding.delivery
    transfers = plan.transfers if plan is not None else ()
    expected = []
    direct = []
    n = 128 * binding.rows
    for rank, member in enumerate(binding.members):
        source = sources[member]
        tile = binding.fields[rank, "x"]
        if mode == "local" or mode == "external" and rank in (0, 4):
            assert tile is source and tile.nbytes == 16384
            direct.append(rank)
            size = 16384
        else:
            assert tile.address.base != source.address.base
            expected.append((source.slice(0, n), tile.slice(0, n)))
            size = n
        byte = storage.region("last live byte", source.address + (size - 1), 1)
        with pytest.raises(ValueError, match="reader"):
            storage.preflight(worker, (byte,))
        if size < source.nbytes:
            storage.preflight(
                worker, (storage.region("unused source tail", source.address + size, source.nbytes - size),)
            )
    assert tuple(expected) == transfers
    if expected:
        assert sum(table.nbytes for table in plan.tables) == 80 * len(expected)
        assert plan.members == len({(e.child, e.core) for edge in expected for e in edge})
        for table in plan.tables:
            with pytest.raises(ValueError, match="reader"):
                storage.preflight(worker, (storage.region("directory", table.address, table.nbytes),))
    else:
        assert plan is None and binding.root.children == (0,)
    return direct


def _check_reductions(worker, binding):
    owner = binding.members.index(binding.owner)
    record = struct.Struct("<QQQIIII")
    for r, core in enumerate(binding.cores):
        fields = binding.fields
        frame = binding.frames[r]
        assert (frame.device_id, frame.core) == (binding.device_ids[0], core)
        header = read(worker, fields[r, "header"], "<u4", (16,))
        tile = read(worker, fields[r, "x"], "<u2", (128, 64))
        assert not np.any(tile[binding.rows :])
        if (r - owner) % 8 >= binding.rows:
            assert not header[2] and (r, "sum_table") not in fields
            continue
        directory = fields[r, "sum_table"]
        assert directory.address == frame.address + int(header[2])
        table = read(worker, directory, "u1", (8 * record.size,)).tobytes()
        for i in range(8):
            source = fields[i, "partial"]
            assert record.unpack_from(table, i * record.size) == (
                source.address.base,
                0,
                binding.rows * 512,
                binding.device_ids[0],
                binding.cores[i],
                1,
                0,
            )


def _check_k_preflight(worker, inputs, devices, binding):
    tables = [e for (_, name), e in binding.fields.items() if name == "sum_table"]
    assert len(tables) == 8 and all(e.nbytes == 8 * 40 for e in tables)
    with pytest.MonkeyPatch.context() as guard:

        def reject(*args, **kwargs):
            pytest.fail("K copied or submitted before validating all directories")

        guard.setattr(worker, "copy_to", reject)
        guard.setattr(worker, "_submit_locked", reject)
        for address in (tables[0].address, tables[-1].address + (tables[-1].nbytes - 1)):
            byte = storage.region("busy table", address, 1)
            with storage.reservation(worker, [byte]), pytest.raises(ValueError, match="overlaps retained"):
                program.prepare(worker, inputs, device_ids=devices)


def _check_changed_wk(worker, binding, inputs, registration):
    # After the completed operator's final read, replace the real field in place.
    address = binding.fields[0, "wk"].address
    wk = bytearray(np.ascontiguousarray(inputs["wk"][:, :64]).tobytes())
    wk[0] ^= 1
    upload(worker, address, wk)
    with pytest.raises(ValueError, match="generation"):
        binding.validate()
    with pytest.MonkeyPatch.context() as guard:
        guard.setattr(worker, "_submit_locked", lambda *args, **kwargs: pytest.fail("stale WK reached submit"))
        with pytest.raises(ValueError, match="generation"):
            binding.launch(registration)


def _check_cache(worker, cache, inputs):
    records = pipeline_case.reference(inputs)["k_pipeline_records"][0]
    split_slots = (252, 253, 254, 255, 0, 1, 2, 3)
    combined_slots = tuple(range(124, 132))
    for owner in cache["split_k"]["owners"]:
        values = {
            name: read(worker, cache[name]["endpoints"][owner], "u1", cache[name]["shape"])
            for name in ("split_k", "split_s", "combined_k")
        }
        masks = {name: np.zeros(value.shape, bool) for name, value in values.items()}
        for row, (split, combined) in enumerate(zip(split_slots, combined_slots, strict=True)):
            np.testing.assert_array_equal(values["split_k"][split], records[row, :64])
            np.testing.assert_array_equal(values["split_s"][split], records[row, 64:])
            group, lane = divmod(combined, 8)
            np.testing.assert_array_equal(values["combined_k"][group, 64 * lane : 64 * (lane + 1)], records[row, :64])
            np.testing.assert_array_equal(
                values["combined_k"][group, 512 + 4 * lane : 516 + 4 * lane], records[row, 64:]
            )
            masks["split_k"][split] = True
            masks["split_s"][split] = True
            masks["combined_k"][group, 64 * lane : 64 * (lane + 1)] = True
            masks["combined_k"][group, 512 + 4 * lane : 516 + 4 * lane] = True
        for name, value in values.items():
            assert np.all(value[~masks[name]] == 0xA5)
