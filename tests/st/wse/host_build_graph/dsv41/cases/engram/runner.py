# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Observe Engram output views and every executed peer read."""

import struct

import numpy as np
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.placement import check_endpoint

from ...common.exchange.native import upload
from ...common.fixed_global_regions import native_span
from ...common.tensor_transfer import Endpoint
from ...operators.engram import program
from ...operators.engram.kernels.orchestration import deploy as stages
from ...operators.engram.kernels.orchestration import layout as L
from ..common.native_validation import read
from . import golden


def check_directories(binding):
    if binding.all_masked:
        assert binding.peers is None
        return

    def check_table(raw, offset, ranks, local_rank, expected_sites, expected_bufs, arena_bounds):
        actual = struct.unpack_from("<I", raw, offset)[0]
        assert actual == local_rank
        members = struct.unpack_from(f"<{2 * ranks}I", raw, offset + 4)
        actual_sites = list(zip(members[::2], members[1::2], strict=True))
        assert actual_sites == expected_sites
        buf_off = offset + ((4 + 8 * ranks + 3) & ~3)
        for rank_idx, (src_bytes, dst_bytes, need_notify) in enumerate(expected_bufs):
            src_o, src_n, dst_o, dst_n, scr_o, scr_n, notify_o, counter_n = struct.unpack_from(
                "<8I", raw, buf_off + 32 * rank_idx
            )
            a_base, a_end = arena_bounds[rank_idx]
            assert src_n == src_bytes and dst_n == dst_bytes
            for off, n in ((src_o, src_n), (dst_o, dst_n), (scr_o, scr_n)):
                if n:
                    assert a_base <= off and off + n <= a_end
            if need_notify:
                assert counter_n > 0 and notify_o % 4 == 0
                assert a_base + 17344 <= notify_o and notify_o + 8 * counter_n <= a_base + L.PACKET
            for x_o, x_n, y_o, y_n in (
                (src_o, src_n, dst_o, dst_n),
                (src_o, src_n, scr_o, scr_n),
                (dst_o, dst_n, scr_o, scr_n),
            ):
                if x_n and y_n:
                    assert x_o + x_n <= y_o or y_o + y_n <= x_o

    def check_zero(raw, offset, size):
        assert raw[offset : offset + size] == b"\x00" * size

    all_sites = [(arena.device_id, arena.core) for arena in binding.arenas]
    all_bounds = []
    for arena in binding.arenas:
        win = binding.worker.device_memory(worker_id=arena.child).get_base_addr(coreid=arena.core)
        start = arena.address.base - win.base
        all_bounds.append((start, start + arena.nbytes))
    directories = []
    for r, (tensor, arena) in enumerate(zip(binding.peers.endpoints, binding.arenas, strict=True)):
        address, size = native_span(tensor)
        assert size == L.TABLE_BYTES
        owner = Endpoint(arena.address + (address - arena.address.base), size, arena.child, arena.core, arena.device_id)
        raw = read(binding.worker, owner, "u1", (size,)).tobytes()
        assert raw[0] == 1 and raw[1 : L.READY_BYTES] == b"\x00" * (L.READY_BYTES - 1)
        check_table(raw, L.READY_BYTES, 80, r, all_sites, [(768, 768, True)] * 80, all_bounds)
        if r < 4:
            check_table(raw, L.READY_BYTES + 3204, 4, r, all_sites[:4], [(12672, 50688, True)] * 4, all_bounds[:4])
        else:
            check_zero(raw, L.READY_BYTES + 3204, 164)
        root = r % 4
        bcast_sites = [all_sites[4 * i + root] for i in range(20)]
        bcast_bounds = [all_bounds[4 * i + root] for i in range(20)]
        bcast_bufs = [(50688 if i == 0 else 0, 50688, i != 0) for i in range(20)]
        check_table(raw, L.READY_BYTES + 3204 + 164, 20, r // 4, bcast_sites, bcast_bufs, bcast_bounds)
        if r < 4 and binding.write_lookup:
            row_bufs = [(192, 768 if i == 0 else 0, i == 0) for i in range(4)]
            check_table(raw, L.READY_BYTES + 3204 + 164 + 804, 4, r, all_sites[:4], row_bufs, all_bounds[:4])
        else:
            check_zero(raw, L.READY_BYTES + 3204 + 164 + 804, 164)
        directories.append(size)
    assert sum(directories) == 80 * L.TABLE_BYTES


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
