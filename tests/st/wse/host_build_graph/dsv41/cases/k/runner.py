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
from pathlib import Path

import numpy as np
import pytest
from simpler import WorkerSpec
from simpler.task_interface import CallConfig
from simpler.worker import Worker

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.host_build_graph.dsv41.cases.common.indexer_checks import check_replaced_input
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import check_groups, read
from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import check_projection
from tests.st.wse.host_build_graph.dsv41.cases.k import pipeline_case
from tests.st.wse.host_build_graph.dsv41.common import c1_cache
from tests.st.wse.host_build_graph.dsv41.common import collective_reqs as reqs
from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as storage
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Edge, Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.k import program

from . import application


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


def _binding_mode(worker, inputs, mode, memories, *, device_ids=(0, 1, 2, 3)):
    """Keep the original pipeline operands; adapt only resident binding/ready edges."""

    prepared = dict(inputs)
    producer = None
    cache = None
    members = (5, 31, 62, 93, 17, 44, 75, 106)
    prepared.update(k_members=members, k_owner=62, kernel_id=4)
    if mode in ("external", "local", "prefix"):
        bindings = {}
        for rank, owner in enumerate(members):
            child, core = (rank % 4, 20 + rank // 4) if mode == "external" else (0, 10 + rank)
            payload = np.pad(
                inputs["x"][:, rank * 64 : (rank + 1) * 64], ((0, 128 - len(inputs["x"])), (0, 0))
            ).tobytes()
            if mode == "prefix":
                payload = payload[: 128 * len(inputs["x"])]
            address = memories[child].get_base_addr(coreid=core) + 0x900000
            endpoint = Endpoint(address, len(payload), child, core, device_ids[child])
            upload(worker, address, payload)
            bindings[owner] = endpoint
        prepared["input_bindings"] = bindings
    elif mode == "latent":
        payload = np.ascontiguousarray(inputs["x"]).tobytes()
        source = Endpoint(memories[1].get_base_addr(coreid=20) + 0x900000, len(payload), 1, 20, device_ids[1])
        destination = Endpoint(memories[2].get_base_addr(coreid=20) + 0x900000, len(payload), 2, 20, device_ids[2])
        upload(worker, source.address, payload)
        producer = (Edge(source, destination),)
        prepared["latent_source"] = dict(
            dtype="bf16", rows=8, cols=512, owner=80, endpoint=destination, ready_after_task=0
        )
    elif mode == "cache":
        owners = (7, 30, 63, 90)
        placement = {owner: (child, 12) for child, owner in enumerate(owners)}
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
        assert len(plan.tables) == 120
        assert plan.members == len({(e.child, e.core) for edge in expected for e in edge})
        for table in plan.tables:
            with pytest.raises(ValueError, match="reader"):
                storage.preflight(worker, (storage.region("directory", table.address, table.nbytes),))
    else:
        assert plan is None and binding.root.children == (0,)
    return direct


def _check_reductions(worker, binding):
    owner = binding.members.index(binding.owner)
    order = [owner] + [i for i in range(8) if i != owner]
    payload = binding.rows * 512
    for r, core in enumerate(binding.cores):
        fields = binding.fields
        frame = binding.frames[r]
        assert (frame.device_id, frame.core) == (binding.device_ids[0], core)
        header = read(worker, fields[r, "header"], "<u4", (17,))
        tile = read(worker, fields[r, "x"], "<u2", (128, 64))
        assert not np.any(tile[binding.rows :])
        directory = fields[r, "lanes"]
        assert directory.address == frame.address + int(header[2])
        assert fields[r, "notify"].address == frame.address + int(header[4])
        assert directory.nbytes == 544
        table = read(worker, directory, "<u4", (directory.nbytes // 4,))
        l_rank = order.index(r)
        red_buf = table[8 + 8 * l_rank : 8 + 8 * (l_rank + 1)]
        red_scratch, red_cnt = reqs.reduce_requirements(8, l_rank, payload, 4)
        assert int(red_buf[1]) == payload
        assert int(red_buf[3]) == (payload if l_rank == 0 else 0)
        assert int(red_buf[5]) == red_scratch and int(red_buf[7]) == red_cnt
        counts = read(worker, fields[r, "notify"], "<u4", (16,))
        if red_cnt:
            assert tuple(counts[:red_cnt]) == tuple(counts[red_cnt : 2 * red_cnt]) == (payload,) * red_cnt


def _check_k_preflight(worker, inputs, devices, binding):
    tables = [e for (_, name), e in binding.fields.items() if name == "lanes"]
    assert len(tables) == 8 and all(e.nbytes == 544 for e in tables)
    with pytest.MonkeyPatch.context() as guard:

        def reject(*args, **kwargs):
            pytest.fail("K copied or submitted before validating all directories")

        guard.setattr(worker, "copy_to", reject)
        guard.setattr(worker, "submit", reject)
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
        guard.setattr(worker, "submit", lambda *args, **kwargs: pytest.fail("stale WK reached submit"))
        with pytest.raises(ValueError, match="generation"):
            binding.launch(registration)


def _check_cache(worker, cache, inputs, *, owner_rank=None):
    records = pipeline_case.reference(inputs, owner_rank=owner_rank)["k_pipeline_records"][0]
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


def run_case(
    case,
    work,
    *,
    chip_level=0,
    profile=None,
    repetitions=2,
    pto_isa_root=None,
    source_mode=None,
    k_postprocess="single_pe_sram",
    device_ids=(0, 1, 2, 3),
    placement=None,
):
    _profile(profile)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    compiled = program.build(build_dir=work / "build", pto_isa_root=pto_isa_root, k_postprocess=k_postprocess)
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in device_ids]),
        platform="wsesim",
        runtime="host_build_graph",
    ) as worker:
        worker.init()
        for child in range(4):
            memory = worker.device_memory(worker_id=child)
            memory.get_base_addr(coreid=29)
            with pytest.raises((ValueError, RuntimeError, IndexError)):
                memory.get_base_addr(coreid=30)

        memories = tuple(worker.device_memory(worker_id=child) for child in range(4))
        evidence = []
        pipeline_ref = {}

        def run(inputs):  # noqa: PLR0912
            if case in ("pipeline", "pipeline_cann"):
                inputs = dict(inputs, kernel_id=1, k_members=tuple(reversed(range(8))), k_owner=3)
            producer = None
            cache = None
            if source_mode is not None:
                inputs, producer, cache = _binding_mode(worker, inputs, source_mode, memories, device_ids=device_ids)
            probe = case == "pipeline" and not evidence and placement is None and source_mode is None
            binding = program.prepare(
                worker, inputs, device_ids=device_ids, placement=placement, producer=producer or ()
            )
            if placement is not None:
                assert tuple(loc[1] for loc in binding.placement.values()) == placement[0]
            config = CallConfig()
            config.enable_chip_swimlane = chip_level
            config.enable_dep_gen = True
            config.output_prefix = str(work / f"capture-{len(evidence)}")
            registration = compiled.register(binding)
            run = binding.launch(registration, config)
            direct = []
            if "input_bindings" in inputs:
                direct = _check_external_reads(worker, binding, inputs["input_bindings"], source_mode)
            binding.finish(run, timeout=600)
            if "input_bindings" in inputs and binding.delivery is not None:
                plan = binding.delivery
                sends = sum(int(read(worker, t, "<u4", (t.nbytes // 4,))[1]) for t in plan.tables)
                assert sends == len(plan.transfers)
            check_projection(config.output_prefix, device_ids, binding=binding, entry=registration.handle)
            if cache is not None:
                _check_cache(worker, cache, inputs, owner_rank=binding.members.index(binding.owner))
                assert binding.generation.revision == 1
            publications = set()
            consumptions = set()
            for plan in (binding.producer, binding.delivery, binding.writeback):
                if plan is not None:
                    for src, dst, *_ in plan.transfers:
                        publications.add(src.device_id)
                        consumptions.add(dst.device_id)
            evidence.append(
                dict(
                    case=case,
                    source_mode=source_mode,
                    k_postprocess=k_postprocess,
                    compute_devices=[binding.device_ids[0]],
                    direct_x_ranks=direct,
                    compute_placement=[
                        dict(logical=member, child=child, core=core, device=device)
                        for member, (child, core, device) in binding.placement.items()
                    ],
                    logical_owner=binding.owner,
                    publication_devices=sorted(publications),
                    consumption_devices=sorted(consumptions),
                    expected_devices=sorted(binding.device_ids[i] for i in binding.root.children),
                )
            )
            if binding.pipeline:
                _check_reductions(worker, binding)
                owner = binding.members.index(binding.owner)
                pipeline_ref.clear()
                pipeline_ref.update(pipeline_case.reference(inputs, owner_rank=owner))
                rows = inputs["x"].shape[0]
                result = {}
                for name, dtype, shape in (
                    ("partial", "<f4", (128, 128)),
                    ("rope", "bf16", (rows, 128)),
                    ("output", "bf16", (rows, 128)),
                    ("records", "u1", (rows, 68)),
                ):
                    endpoint = binding.fields[owner, name] if name == "partial" else binding.outputs[name]
                    result["k_pipeline_" + name] = read(worker, endpoint, dtype, shape)[:rows][None]
                if probe:
                    _check_changed_wk(worker, binding, inputs, registration)
                if source_mode in ("external", "local", "prefix"):
                    rank = len(evidence) - 1
                    source = inputs["input_bindings"][binding.members[rank]]
                    live = source if rank in direct else source.slice(0, 128 * rows)
                    check_replaced_input(binding, registration, live)
                if source_mode == "latent":
                    source = binding.producer.transfers[0][0] if len(evidence) == 1 else binding.delivery.tables[-1]
                    check_replaced_input(binding, registration, source)
                registration.retire(run)
                if probe:
                    _check_k_preflight(worker, inputs, device_ids, binding)
                binding.batch.close()
                return result
            result = {}
            for name, shape, dtype in (
                ("reduced", (3, 128), "<f4"),
                ("gamma", (1, 128), "bf16"),
                ("sine", (3, 64), "<f4"),
                ("cosine", (3, 64), "<f4"),
                ("ht", (128, 128), "bf16"),
                ("rope", (3, 128), "bf16"),
                ("output", (3, 128), "bf16"),
                ("records", (3, 68), "u1"),
                ("payload", (3, 64), "u1"),
                ("scales", (3, 4), "u1"),
            ):
                result[name] = read(worker, binding.fields[0, name], dtype, shape)[None]
            registration.retire(run)
            binding.batch.close()
            return result

        checks = []

        def observe(inputs):
            observed.clear()
            observed.update(run(inputs))
            return observed

        def compare(actual, expected=None, *, exact=False, final_check=None):
            name = next(name for name, array in observed.items() if array is actual)
            if final_check is None:
                compare_exact(actual, pipeline_ref.get(name, expected), exact=exact)
                checks.append(dict(output=name, check="exact", elements=actual.size))
                return
            groups.setdefault(final_check, []).append(name)

        observed = {}

        for _ in range(repetitions):
            groups = {}
            application.example(case, observe, compare)
            owner = evidence[-1]["logical_owner"]
            views = {field: {owner: array[0]} for field, array in observed.items()}
            checks.extend(check_groups(case, application.final_checks, groups, views))
        (work / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
        (work / "binding-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        return dict(
            case=case,
            repetitions=repetitions,
            devices=sorted({device for record in evidence for device in record["expected_devices"]}),
            compute_devices=[device_ids[0]],
            evidence=evidence,
            ordered_members=[entry["logical"] for entry in evidence[-1]["compute_placement"]],
        )
