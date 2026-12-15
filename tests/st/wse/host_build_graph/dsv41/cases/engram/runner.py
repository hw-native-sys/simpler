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
from simpler import Worker
from simpler.task_interface import CallConfig

from ...common.exchange.native import upload
from ...common.peer_binding import ROUTE_BYTES
from ...common.tensor_transfer import Endpoint
from ...operators.engram import program
from ...operators.engram.kernels.orchestration import layout as L
from ..common.native_validation import read
from . import application


def verify_routes(worker, binding, device_ids, owners):
    counts = {}
    for rank, arena in enumerate(binding.arenas):
        child, core = owners[rank] % 4, owners[rank] // 4
        assert (arena.child, arena.device_id, arena.core) == (child, device_ids[child], core)
        assert binding.outputs["y"][rank].address.base == arena.address.base + L.Y
        raw = read(worker, arena.slice(L.ROUTES, 92 * ROUTE_BYTES), "u1", (-1,))
        spans = {pe: ("packet", pe, L.SOURCE_PACKET, 12672) for pe in range(4)}
        if binding.observe_lookup and rank == 0:
            spans.update({4 + pe: ("rows", pe, L.SOURCE_ROWS, 192) for pe in range(4)})
        if not binding.all_masked:
            if rank < 4:
                spans.update({8 + r: ("reduce", r, rank * 128, 128) for r in range(80)})
            spans.update({88 + pe: ("gather", pe, pe * 128, 128) for pe in range(4) if pe != rank})
        for index in range(92):
            record = struct.unpack_from("<5Q4I", raw, index * ROUTE_BYTES)
            if index not in spans:
                assert not any(record)
                continue
            role, source, offset, size = spans[index]
            src = binding.arenas[source]
            remote = src.device_id != arena.device_id
            address = binding.peers.publications[source][child].base if remote else src.address.base
            extent = (L.PACKET if binding.observe_lookup else L.SOURCE_ROWS) if source < 4 else L.SOURCE_PACKET
            assert record == (
                src.address.base,
                extent,
                offset,
                address + offset,
                size,
                src.device_id,
                src.core,
                arena.device_id,
                remote,
            ), (rank, role, source, record)
            tally = counts.setdefault(role, dict(sram=0, gm=0))
            tally["gm" if remote else "sram"] += 1
    assert all(t["gm"] and t["sram"] for t in counts.values())
    return counts


def run_case(case, work, *, device_ids, chip_level):
    work = Path(work)
    owners = tuple(range(1, 120)) + (0,) if case == "remapped" else tuple(range(120))
    worker = Worker(
        level=3,
        platform="wsesim",
        runtime="host_build_graph",
        transport="local",
        device_ids=device_ids,
        num_sub_workers=0,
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
            binding = application.deploy(worker, inputs, case=case, owners=owners, device_ids=device_ids)
            config = CallConfig()
            config.enable_chip_swimlane = chip_level
            config.output_prefix = str(work / "capture")
            completion = binding.launch(entry, config=config)
            completion.wait(timeout=600)
            evidence["routes"] = verify_routes(worker, binding, device_ids, owners)
            outputs = {}
            for name, endpoints in binding.outputs.items():
                dtype = "bf16" if name in ("kv", "y", "low_amplitude_y") else "u1"
                rows = 1 if name.startswith("masked_y_") or name == "low_amplitude_y" else 8
                outputs[name] = np.stack([read(worker, e, dtype, (rows, -1)) for e in endpoints])
                names[id(outputs[name])] = name
            if case == "all_masked":
                check_passthrough(worker, device_ids, binding, completion)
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
    regions = tuple(Endpoint(base + offset, sentinel.nbytes, 0, 0, device_ids[0]) for offset in (L.ARENA, L.WINDOWS))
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
    front = binding.stages["front"]
    tail = binding.stages["hc_ffn"]
    resident = inputs.resident or {}
    for rank, y in enumerate(binding.outputs["engram_y"]):
        assert y is stage.outputs["y"][rank]
        assert y is front.outputs["x"][rank] and y is tail.residual[rank]
        if "x" in resident:
            assert stage.residual[rank] is resident["x"]["endpoints"][rank]
        if "pre_mix" in resident:
            assert front.front.inputs["pre_mix"][rank] is resident["pre_mix"]["endpoints"][rank]
    if stage.all_masked:
        assert stage.peers is None and stage.outputs["y"] is stage.residual
        return {"bypass": True}
    return verify_routes(worker, stage, binding.device_ids, range(120))


def check_passthrough(worker, device_ids, binding, completion):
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
