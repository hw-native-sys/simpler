# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Observe Engram output views and every executed peer read."""

import json
import struct
from pathlib import Path

import numpy as np
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.placement import check_endpoint, check_launches

from ...common.exchange.native import upload
from ...common.fixed_global_regions import native_span
from ...common.tensor_transfer import Endpoint
from ...operators.engram import program
from ...operators.engram.kernels.orchestration import deploy as stages
from ...operators.engram.kernels.orchestration import layout as L
from ..common.native_validation import read
from . import application, golden


def check_directories(binding):
    if binding.all_masked:
        assert binding.peers is None
        return
    directories = []
    for r, (tensor, arena) in enumerate(zip(binding.peers.endpoints, binding.arenas, strict=True)):
        n = 80 if r < 4 else 4
        address, size = native_span(tensor)
        assert size == 40 * n
        owner = Endpoint(arena.address + (address - arena.address.base), size, arena.child, arena.core, arena.device_id)
        data = read(binding.worker, owner, "u1", (size,)).tobytes()
        expected = []
        for source, ep in enumerate(binding.arenas[:n]):
            span = 384 if source >= 4 else (L.ROWS + 192 if binding.write_lookup else 51072)
            expected.append((ep.address.base, 0, span, ep.device_id, ep.core, 1, 0))
        assert list(struct.iter_unpack("<QQQIIII", data)) == expected
        directories.append(size)
    assert sum(directories) == 24960


def check_owners(binding, device_ids, owners, placement=None):
    check_directories(binding)
    for rank, arena in enumerate(binding.arenas):
        child, core = owners[rank] % 4, owners[rank] // 4
        if placement is not None:
            core = placement[child][rank // 4]
            for endpoint in (arena, binding.residual[rank], binding.outputs["y"][rank]):
                check_endpoint(binding.worker, endpoint, device_ids, child, core)
        assert (arena.child, arena.device_id, arena.core) == (child, device_ids[child], core)
        assert binding.outputs["y"][rank].address.base == arena.address.base + (
            0 if binding.all_masked else arena.nbytes
        )


def run_case(case, work, *, chip_level=0, device_ids, placement=None):
    work = Path(work)
    owners = tuple(range(1, 120)) + (0,) if case == "remapped" else tuple(range(120))
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in device_ids]),
        platform="wsesim",
        runtime="host_build_graph",
        transport="mailbox",
    )
    try:
        entry = worker.register(program.build(build_dir=work / "build"))
        worker.init()
        evidence = dict(case=case, device_ids=list(device_ids), owners=owners[:80], checks={})
        names = {}

        def run(inputs):
            if case == "fixed_batch":
                verify_rejected_inputs_preserve_sram(worker, inputs, device_ids)
            if case == "remapped":
                with np.testing.assert_raises_regex(ValueError, "requires an explicit owners"):
                    application.deploy(worker, inputs, case=case, device_ids=device_ids)
            binding = application.deploy(
                worker, inputs, case=case, owners=owners, placement=placement, device_ids=device_ids
            )
            config = CallConfig()
            config.enable_chip_swimlane = chip_level
            config.output_prefix = str(work / "capture")
            completion = binding.launch(entry, config=config)
            if completion is not None:
                completion.wait(timeout=600)
            check_owners(binding, device_ids, owners, placement)
            if not binding.all_masked:
                for rank in (0, 79):
                    arena = binding.arenas[rank]
                    table, size = native_span(binding.peers.endpoints[rank])
                    for offset in (
                        L.WEIGHT,
                        L.WEIGHT_SCALES,
                        L.GATE_WEIGHT,
                        L.IMAGE_MASK,
                        table - arena.address.base + size - 1,
                    ):
                        with np.testing.assert_raises_regex(ValueError, "overlaps retained"):
                            upload(worker, arena.address + offset, b"\x00")
            if placement is not None:
                check_launches(config, entry, placement, [20], group_devices=device_ids, die_group=True)
            outputs = {}
            for name, endpoints in binding.outputs.items():
                dtype = "bf16" if name in ("kv", "y", "low_amplitude_y") else "u1"
                rows = 1 if name.startswith("masked_y_") or name == "low_amplitude_y" else 8
                outputs[name] = np.stack([read(worker, e, dtype, (rows, -1)) for e in endpoints])
                names[id(outputs[name])] = name
            if case == "fixed_batch":
                lookup_inputs = inputs
                if placement is not None:
                    lookup_inputs = dict(inputs, x=dict(endpoints=binding.residual, completion=completion))
                    with np.testing.assert_raises_regex(ValueError, "Resident residual"):
                        program.deploy(worker, lookup_inputs, owners=owners, device_ids=device_ids)
                _check_layer_lookup(
                    worker,
                    lookup_inputs,
                    owners,
                    device_ids,
                    entry,
                    work,
                    outputs["y"],
                    evidence,
                    chip_level,
                    placement,
                )
            if case == "all_masked":
                check_passthrough(worker, device_ids, binding, completion, entry, work, chip_level)
            return outputs

        def compare(actual, expected, *, exact=False, atol=0, rtol=0, max_nrms=None):
            name = names[id(actual)]
            assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
            if exact or max_nrms is None:
                np.testing.assert_array_equal(actual, expected, err_msg=name)
                evidence["checks"][name] = dict(passed=True, exact=True, elements=expected.size)
                return
            metrics = []
            for rank, (observed, reference) in enumerate(zip(actual, expected, strict=True)):
                ref = reference.astype("f8")
                delta = np.abs(observed.astype("f8") - ref)
                norm = float(np.linalg.norm(ref.ravel()))
                error = float(np.linalg.norm(delta.ravel()))
                assert (
                    np.isfinite(delta).all() and (delta <= atol + rtol * np.abs(ref)).all() and error <= max_nrms * norm
                ), (name, rank, delta.max(), error, norm)
                metrics.append(dict(owner=rank, max_abs=float(delta.max()), nrms=error / norm if norm else 0))
            evidence["checks"][name] = dict(passed=True, owners=metrics, elements=expected.size)

        application.example(case, run, compare)
        assert set(names.values()) == set(evidence["checks"])
        (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        return evidence
    finally:
        worker.close()


def verify_rejected_inputs_preserve_sram(worker, inputs, device_ids):
    base = worker.device_memory(worker_id=0).get_base_addr(coreid=0)
    sentinel = np.full(64, 0xA5, dtype=np.uint8)
    count = np.unique(stages.prepare_lookup(inputs)[-1][:2]).size
    offsets = (L.arena_bytes(0, False, count) + L.SHARD, L.lookup_base(0, False) + L.WINDOWS)
    regions = tuple(Endpoint(base + offset, sentinel.nbytes, 0, 0, device_ids[0]) for offset in offsets)
    for region in regions:
        upload(worker, region.address, sentinel.tobytes())

    for field, error in (("table_codes", "table_codes"), ("wkv_codes", "Expected WKV codes")):
        invalid_inputs = dict(inputs, **{field: inputs[field][:0]})
        with np.testing.assert_raises_regex(ValueError, error):
            program.deploy(worker, invalid_inputs, device_ids=device_ids)
        for region in regions:
            np.testing.assert_array_equal(read(worker, region, "u1", (-1,)), sentinel, err_msg=field)


def verify_handoff(worker, binding, inputs):
    stage = binding.stages["engram"]
    check_directories(stage)
    front = binding.stages["front"]
    tail = binding.stages["hc_ffn"]
    resident = inputs.resident or {}
    for rank, y in enumerate(binding.outputs["engram_y"]):
        assert y is stage.outputs["y"][rank]
        source, mix = front["hc"]["operands"][rank]
        assert native_span(source) == (y.address.base, y.nbytes)
        original = front.outputs["x"][rank]
        residual = tail["resident"]["residual"][rank]
        assert native_span(residual.tensor) == (original.address.base, original.nbytes)
        assert (residual.child, residual.device, residual.core) == (original.child, original.device_id, original.core)
        if "x" in resident:
            assert stage.residual[rank] is resident["x"]["endpoints"][rank]
        if "pre_mix" in resident:
            pre_mix = resident["pre_mix"]["endpoints"][rank]
            assert native_span(mix) == (pre_mix.address.base, pre_mix.nbytes)
    assert stage.worker is worker
    if stage.all_masked:
        assert stage.peers is None and stage.outputs["y"] is stage.residual
        return {"bypass": True}
    for rank, arena in enumerate(stage.arenas):
        y = stage.outputs["y"][rank]
        assert (y.device_id, y.core) == (arena.device_id, arena.core)
        assert y.nbytes == L.SHARD and y.address.base != arena.address.base
    return {"bypass": False}


def _check_layer_lookup(worker, inputs, owners, device_ids, entry, work, reference, evidence, chip_level, placement):
    quiet = program.deploy(
        worker,
        inputs,
        owners=owners,
        device_ids=device_ids,
        lookup_outputs=False,
        placement=placement,
        arena_offset=8 * 1024**2,
    )
    if placement is not None:
        assert quiet.residual is inputs["x"]["endpoints"]
    assert tuple(quiet.outputs) == ("y",) and quiet.write_lookup is False
    config = CallConfig()
    config.enable_chip_swimlane = chip_level
    config.output_prefix = str(work / "capture-layer-lookup")
    quiet.launch(entry, config=config).wait(timeout=600)
    observed = np.stack([read(worker, endpoint, "bf16", (8, -1)) for endpoint in quiet.outputs["y"]])
    np.testing.assert_array_equal(observed, reference)
    evidence["layer_lookup_y"] = dict(passed=True, exact=True, elements=int(observed.size))


def check_passthrough(worker, device_ids, binding, completion, entry, work, chip_level):
    mask = np.ones(8, dtype=bool)
    upstream = binding.resident_output(completion)
    resident = program.deploy(worker, dict(image_mask=mask, x=upstream), device_ids=device_ids)
    assert resident.peers is None and resident.launch(None) is completion
    assert resident.outputs["y"] is upstream["endpoints"]
    bits = (np.arange(8 * 4 * 5120).reshape(8, 4, 5120) % 128 + 0x3F00).astype("<u2")
    bits[..., 0] = 0x8000
    bits[..., 1] = 0x7FA5
    owners = tuple(reversed(range(120)))
    for x in (bits, (bits.astype("<u4") << 16).view("<f4")):
        host = program.deploy(
            worker, dict(image_mask=mask, x=x), device_ids=device_ids, owners=owners, arena_offset=4 * 1024**2
        )
        assert host.peers is None and host.launch(None) is None
        for rank, y in enumerate(host.outputs["y"]):
            owner = owners[rank]
            assert (y.device_id, y.core) == (device_ids[owner % 4], owner // 4)
            np.testing.assert_array_equal(read(worker, y, "<u2", (8, 4, 64)), bits[..., rank * 64 : (rank + 1) * 64])

    produced = program.deploy(
        worker,
        golden.make_inputs("fixed_batch"),
        device_ids=device_ids,
        lookup_outputs=True,
        arena_offset=8 * 1024**2,
    )
    config = CallConfig()
    config.enable_chip_swimlane = chip_level
    config.output_prefix = str(work / "capture-producer")
    handle = produced.launch(entry, config=config)
    assert handle is not None
    handle.wait(timeout=600)
    observed = [read(worker, endpoint, "<u2", (8, 4, 64)) for endpoint in produced.outputs["y"]]
    chained = program.deploy(
        worker,
        dict(image_mask=mask, x=dict(endpoints=produced.outputs["y"], completion=handle)),
        device_ids=device_ids,
    )
    assert chained.peers is None and chained.outputs["y"] is produced.outputs["y"]
    assert chained.launch(None) is handle
    for endpoint, previous in zip(chained.outputs["y"], observed, strict=True):
        np.testing.assert_array_equal(read(worker, endpoint, "<u2", (8, 4, 64)), previous)
