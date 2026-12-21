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
from simpler.task_interface import CallConfig
from simpler.worker import Worker

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import check_groups, read
from tests.st.wse.host_build_graph.dsv41.cases.k import pipeline_case
from tests.st.wse.host_build_graph.dsv41.common import c1_cache, tensor_transfer
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import RegionPlan, upload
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
    if mode == "external":
        bindings = {}
        for rank, owner in enumerate(members):
            child, core = rank % 4, 20 + rank // 4
            payload = np.pad(
                inputs["x"][:, rank * 64 : (rank + 1) * 64], ((0, 128 - len(inputs["x"])), (0, 0))
            ).tobytes()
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
        upload(worker, destination.address, bytes(len(payload)))
        producer = tensor_transfer.prepare(
            worker, [Edge(source, destination)], memories, global_offset=0x68000000, device_ids=device_ids
        )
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


def run_case(
    case,
    work,
    *,
    profile=None,
    repetitions=2,
    pto_isa_root=None,
    source_mode=None,
    k_postprocess="single_pe_sram",
    device_ids=(0, 1, 2, 3),
):
    _profile(profile)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    compiled = program.build(build_dir=work / "build", pto_isa_root=pto_isa_root, k_postprocess=k_postprocess)
    with Worker(
        level=3, platform="wsesim", runtime="host_build_graph", device_ids=device_ids, num_sub_workers=0
    ) as worker:
        worker.init()
        for child in range(4):
            memory = worker.device_memory(worker_id=child)
            memory.get_base_addr(coreid=29)
            with pytest.raises((ValueError, RuntimeError, IndexError)):
                memory.get_base_addr(coreid=30)

        memories = tuple(worker.device_memory(worker_id=child) for child in range(4))
        evidence = []

        def run(inputs):  # noqa: PLR0912
            if case in ("pipeline", "pipeline_cann"):
                inputs = dict(inputs, kernel_id=1, k_members=tuple(reversed(range(8))), k_owner=3)
            producer = None
            cache = None
            if source_mode is not None:
                inputs, producer, cache = _binding_mode(worker, inputs, source_mode, memories, device_ids=device_ids)
            binding = program.prepare(worker, inputs, device_ids=device_ids)
            config = CallConfig()
            config.output_prefix = str(work / "capture")
            config.enable_chip_swimlane = 1
            handles = compiled.register(worker, [len(binding.members)], kernel_id=inputs.get("kernel_id", 4))
            delivery_handles, writeback_handles = binding.register_transport(
                worker, build_dir=work / "transport-build", pto_isa_root=pto_isa_root
            )
            producer_handles = {}
            if producer is not None:
                producer_handles = tensor_transfer.build(
                    build_dir=work / "producer-build", pto_isa_root=pto_isa_root
                ).register(worker, producer.counts)

            def launch(orch, _args, _config):
                ready = producer.launch(orch, producer_handles, config) if producer is not None else ()
                return binding.launch(
                    orch,
                    handles,
                    config,
                    dependencies=ready,
                    delivery_handles=delivery_handles,
                    writeback_handles=writeback_handles,
                )

            worker.submit(launch).wait(timeout=600)
            producer_result = producer.verify(worker) if producer is not None else None
            if cache is not None:
                _check_cache(worker, cache, inputs)
            delivery_result = binding.delivery.verify(worker) if binding.delivery is not None else None
            if source_mode == "external":
                assert delivery_result["measured_bytes"] == 8 * binding.rows * 128
                assert delivery_result["foreign_bytes"] == 6 * binding.rows * 128
            writeback_result = binding.writeback.verify(worker) if binding.writeback is not None else None
            publications = set()
            consumptions = set()
            for plan in (producer, binding.delivery):
                if plan is None:
                    continue
                publications.update(binding.device_ids[child] for group in plan.publications for child in group)
                consumptions.update(
                    binding.device_ids[child]
                    for group in (plan.gathers if isinstance(plan, RegionPlan) else plan.consumptions)
                    for child in group
                )
            if binding.writeback is not None:
                publications.update(
                    binding.device_ids[child] for group in binding.writeback.publications for child in group
                )
                consumptions.update(
                    binding.device_ids[child] for group in binding.writeback.consumptions for child in group
                )
            evidence.append(
                dict(
                    case=case,
                    source_mode=source_mode,
                    k_postprocess=k_postprocess,
                    compute_devices=[binding.device_ids[0]],
                    compute_placement=[
                        dict(logical=member, child=child, core=core, device=device)
                        for member, (child, core, device) in binding.placement.items()
                    ],
                    logical_owner=binding.owner,
                    publication_devices=sorted(publications),
                    consumption_devices=sorted(consumptions),
                    expected_devices=sorted({binding.device_ids[0]} | publications | consumptions),
                    producer_routes=producer_result,
                    delivery_routes=delivery_result,
                    writeback_routes=writeback_result,
                )
            )
            if binding.pipeline:
                table = binding.peers.payloads[0]
                for rank in range(8):
                    raw = read(worker, binding.fields[rank, "routes"], "u1", (4 * 8 * 56,)).tobytes()
                    observed = 0
                    for pe in range(4):
                        for source in range(8):
                            values = struct.unpack_from("<5Q4I", raw, (pe * 8 + source) * 56)
                            if not any(values):
                                continue
                            base, extent, relative, address, count, device, core, consumer, foreign = values
                            actual, _, size, physical, source_core = struct.unpack_from("<3Q2I", table, source * 32)
                            assert (base, extent, device, core, consumer, foreign) == (
                                actual,
                                size,
                                physical,
                                source_core,
                                binding.device_ids[0],
                                0,
                            )
                            assert count == 128 and relative + count <= extent and address == actual + relative
                            observed += 1
                    # One reduction per live row and one final receiver.
                    expected = (
                        8
                        if rank < binding.rows
                        else binding.rows
                        if rank == binding.members.index(binding.owner)
                        else 0
                    )
                    assert observed == 4 * expected, (rank, observed, expected)
                    evidence[-1].setdefault("sum_routes", []).append(dict(rank=rank, records=observed))
                owner = binding.members.index(binding.owner)
                rows = inputs["x"].shape[0]
                result = {}
                for name, dtype, shape in (
                    ("partial", "<f4", (128, 128)),
                    ("rope", "bf16", (rows, 128)),
                    ("output", "bf16", (rows, 128)),
                    ("records", "u1", (rows, 68)),
                ):
                    result["k_pipeline_" + name] = read(worker, binding.fields[owner, name], dtype, shape)[:rows][None]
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
            if inputs.get("diagnostics", False):
                result["norm"] = read(worker, binding.fields[0, "norm"], "bf16", (3, 128))[None]
                result["cube"] = read(worker, binding.fields[0, "cube"], "<f4", (3, 128))[None]
            return result

        checks = []

        def observe(inputs):
            observed.clear()
            observed.update(run(inputs))
            return observed

        def compare(actual, expected=None, *, exact=False, final_check=None):
            name = next(name for name, array in observed.items() if array is actual)
            if final_check is None:
                compare_exact(actual, expected, exact=exact)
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
