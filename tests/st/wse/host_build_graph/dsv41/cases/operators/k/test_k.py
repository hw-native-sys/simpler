# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check Indexer K on one Device."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, physical_core_id, region_owner
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.operators.k import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.k import inputs as application
from tests.st.wse.host_build_graph.dsv41.common.communication.tensor_transfer import Edge, Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.k import program
from tests.st.wse.host_build_graph.dsv41.operators.k import program as c1_cache
from tests.st.wse.host_build_graph.dsv41.operators.k.program import upload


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
        live = program.region("live prefix", source.address, size)
        with pytest.raises(ValueError, match="overlaps"):
            program.require_disjoint((live, program.region("last live byte", source.address + (size - 1), 1)))
        if size < source.nbytes:
            program.require_disjoint((live, program.region("unused tail", source.address + size, source.nbytes - size)))
    assert tuple(expected) == transfers
    if expected:
        assert plan.members == len({(e.child, e.core) for edge in expected for e in edge})
    else:
        assert plan is None
    return direct


def _check_reductions(worker, binding):
    owner = binding.members.index(binding.owner)
    order = [owner, *(i for i in range(8) if i != owner)]
    for r, core in enumerate(binding.cores):
        fields = binding.fields
        frame = binding.frames[r]
        assert (frame.device_id, frame.core) == (binding.device_ids[0], core)
        header = read(worker, fields[r, "header"], "<u4", (16,))
        tile = read(worker, fields[r, "x"], "<u2", (128, 64))
        assert not np.any(tile[binding.rows :])
        directory = fields[r, "lanes"]
        assert directory.address == frame.address + int(header[2])
        words = read(worker, directory, "<u4", (directory.nbytes // 4,))
        assert words[0] == 1 and words[16] == order.index(r)
        for i, source in enumerate(order):
            assert tuple(words[17 + 2 * i : 19 + 2 * i]) == (binding.device_ids[0], binding.cores[source])
            base = worker.device_memory().get_base_addr(coreid=binding.cores[source])
            offset, size = words[33 + 8 * i : 35 + 8 * i]
            assert base + int(offset) == fields[source, "partial"].address
            assert size == binding.rows * 512


def _check_k_preflight(worker, inputs, devices, binding):
    tables = [e for (_, name), e in binding.fields.items() if name == "lanes"]
    assert len(tables) == 8 and all(e.nbytes == 832 for e in tables)
    with pytest.MonkeyPatch.context() as guard:

        def reject(*args, **kwargs):
            pytest.fail("K copied or submitted before validating all directories")

        guard.setattr(worker, "copy_to", reject)
        guard.setattr(worker, "_submit_locked", reject)
        for address in (tables[0].address, tables[-1].address + (tables[-1].nbytes - 1)):
            ep = Endpoint(
                address, 1, 0, tables[0].core if address == tables[0].address else tables[-1].core, devices[0]
            )
            with pytest.raises(ValueError, match="overlaps"):
                program.prepare(worker, inputs, device_ids=devices, live_endpoints=(ep,))


def _check_changed_wk(worker, binding, inputs, registration):
    # After the completed operator's final read, replace the real field in place.
    address = binding.fields[0, "wk"].address
    wk = bytearray(np.ascontiguousarray(inputs["wk"][:, :64]).tobytes())
    wk[0] ^= 1
    binding.image.begin(worker, 0, [program.region("WK", address, len(wk))])
    upload(worker, address, wk)
    binding.image.complete(worker, revision=0)
    with pytest.raises(ValueError, match="generation"):
        binding.validate()
    with pytest.MonkeyPatch.context() as guard:
        guard.setattr(worker, "_submit_locked", lambda *args, **kwargs: pytest.fail("stale WK reached submit"))
        with pytest.raises(ValueError, match="generation"):
            binding.launch(registration)


def _check_cache(worker, cache, inputs):
    records = golden.pipeline_reference(inputs)["k_pipeline_records"][0]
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


pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize(
    "case",
    [
        *application.cases,
        "four_pe_tree",
        "remapped_pipeline",
        "local",
        "external",
        "external_143",
        "latent",
        "cache",
        "prefix",
    ],
)
def test_k(case, tmp_path, st_platform, st_device_ids):
    resident = case in ("local", "external", "external_143", "latent", "cache", "prefix")
    pipeline = resident or "pipeline" in case
    source_case = {"four_pe_tree": "tree_sensitive", "remapped_pipeline": "pipeline"}.get(case, case)
    inputs = (application.pipeline_inputs if pipeline else application.make_inputs)(
        "pipeline" if resident else source_case
    )
    expected = golden.pipeline_reference(inputs) if pipeline else golden.reference(inputs)
    placement = None
    if case == "remapped_pipeline":
        # Move the eight ordered members to Core 143's region.
        placement = list(physical_core_id(owner) for owner in range(CORES))
        placement[:8], placement[-8:] = [143, *placement[-7:]], placement[:8]
    elif case == "external_143":
        placement = tuple(physical_core_id(owner) for owner in range(CORES))
    postprocess = "four_pe" if case == "four_pe_tree" else "single_pe_sram"
    compiled = program.build(build_dir=tmp_path / "build", k_postprocess=postprocess)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        fixture, cache = (), None
        if resident:
            inputs, producer, cache = _binding_mode(
                worker, inputs, case, (worker.device_memory(),), device_ids=st_device_ids
            )
            fixture = producer or ()
        binding = program.prepare(worker, inputs, placement=placement, producer=fixture)
        if case == "local":
            assert binding.cores == tuple(range(10, 18))
            assert binding.delivery is None
            assert all(
                binding.fields[rank, "x"] is inputs["input_bindings"][member]
                for rank, member in enumerate(binding.members)
            )
        entry = compiled.register(binding)
        config = CallConfig()
        config.enable_dep_gen = True
        config.output_prefix = str(tmp_path / "capture")
        run = binding.launch(entry, config)
        binding.finish(run, timeout=120)
        if pipeline:
            rank = binding.members.index(binding.owner)
            rows = inputs["x"].shape[0]
            outputs = {
                "k_pipeline_partial": read(worker, binding.fields[rank, "partial"], "<f4", (128, 128))[:rows][None],
                "k_pipeline_rope": read(worker, binding.outputs["rope"], "bf16", (rows, 128))[None],
                "k_pipeline_output": read(worker, binding.outputs["output"], "bf16", (rows, 128))[None],
                "k_pipeline_records": read(worker, binding.outputs["records"], "u1", (rows, 68))[None],
            }
        else:
            spec = {
                "reduced": ((3, 128), "<f4"),
                "gamma": ((1, 128), "bf16"),
                "sine": ((3, 64), "<f4"),
                "cosine": ((3, 64), "<f4"),
                "ht": ((128, 128), "bf16"),
                "rope": ((3, 128), "bf16"),
                "output": ((3, 128), "bf16"),
                "records": ((3, 68), "u1"),
                "payload": ((3, 64), "u1"),
                "scales": ((3, 4), "u1"),
            }
            outputs = {
                name: read(worker, binding.outputs[name], dtype, shape)[None] for name, (shape, dtype) in spec.items()
            }
        for name, values in expected.items():
            np.testing.assert_array_equal(outputs[name], values)
        if resident:
            _check_reductions(worker, binding)
            if cache is not None:
                _check_cache(worker, cache, inputs)
        calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
        graph = json.loads((tmp_path / "capture/deps.json").read_text())
        (task,) = (item for item in graph["tasks"] if (4 if pipeline else 0) in item["kernel_ids"])
        task_id = str(task["task_id"])
        active = [core for core, row in enumerate(calendar["cores"]) if any(str(job["task"]) == task_id for job in row)]
        assert tuple(active) == tuple(sorted(binding.cores))
        assert len(active) == (8 if pipeline else 1)
        if case == "remapped_pipeline":
            assert 143 in binding.cores
        if case == "external_143":
            assert calendar["cores"][143] and 143 not in binding.cores
        entry.retire(run)
        binding.batch.close()
