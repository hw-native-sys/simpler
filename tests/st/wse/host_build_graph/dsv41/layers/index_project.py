# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind the Indexer to the pending front and the exact ordered Scan roles."""

from simpler.task_interface import DataType

from ..common import indexer_qw
from ..common.deployment import LI_GROUPS, core_lists, require_die
from ..operators.hc_qa.kernels.orchestration.layout import FIELDS
from ..operators.retrieval.kernels.orchestration.layout import partition
from .l0_swa.kernels.orchestration.deploy import index_projection
from .sources import layer_sources


def _active(scan_plan, options, q_placement):
    pinned = core_lists(q_placement, 30) if q_placement is not None else None
    seen = set()
    active = {}
    start = options["index_start"]
    if (
        options["index_ratio"] not in (1, 2)
        or scan_plan.start != start
        or type(start) is not int
        or not 0 <= start <= 131072 - 8
        or len(scan_plan.sites) != 8
        or len(scan_plan.rows) != 8
    ):
        raise ValueError("Indexer requires the matching Scan plan for this eight-token batch")
    for t, group in enumerate(LI_GROUPS):
        visible = (start + t + 1) // options["index_ratio"]
        spans = partition(visible, rescan=layer_sources(options.get("layer", 0))[0] == "c1_reindex")
        for s, (owner, site, n) in enumerate(zip(group, scan_plan.sites[t], scan_plan.rows[t], strict=True)):
            child, core = site
            if (
                type(child) is not int
                or type(core) is not int
                or type(n) is not int
                or child != t // 2
                or not 0 <= core < 30
                or (child, core) in seen
                or n != spans[s].rows
            ):
                raise ValueError("Indexer and Scan differ on the active fragment or physical owner")
            if pinned is not None and pinned[child][owner % 30] != core:
                raise ValueError("explicit Scan placement differs from the actual Q and W owners")
            seen.add((child, core))
            if n:
                active[t, s] = (child, core)
    return active


def _front(batch, front, devices):
    hc = front["hc"]
    qkv = front["qkv"]
    if front["batch"] is not batch or front["worker"] is not batch.worker or tuple(front["device_ids"]) != devices:
        raise ValueError("Indexer requires the front in the same batch and Device order")
    qa = core_lists(hc["cores"], 20)
    query_rows = core_lists(qkv["query_cores"], 16)
    if any(not set(q) <= set(dense) for q, dense in zip(query_rows, qa, strict=True)):
        raise ValueError("Indexer QR replicas are outside the HC/QA cohort")
    norm = []
    for r in range(80):
        c = r % 4
        k = qa[c][r // 4]
        address = hc["allocations"][c][k] + FIELDS["norm"][0]
        original = front["outputs"]["norm"]["windows"][c][k]
        if tuple(original.shapes) != (8, 64) or DataType(original.dtype) != DataType.BFLOAT16:
            raise ValueError("Indexer requires the actual BF16 norm projection")
        operand = batch.view(original, child=c, core=k, address=address)
        if operand.device != devices[c]:
            raise ValueError("HC norm does not belong to the selected Device")
        norm.append(operand)
    targets, tables = front["delivery"]["qr"]
    # V8 K226 QR plan: header + gather(80) + broadcast(64) tables plus role-specific scratch/notify.
    min_frame_bytes = (24 + (80 + 64) * 36 + 63) & ~63
    if (
        len(targets) != 64
        or len(tables) != 4
        or any(
            len(row) != 20
            or any(
                len(t.shapes) != 1 or t.shapes[0] < min_frame_bytes or DataType(t.dtype) != DataType.UINT8 for t in row
            )
            for row in tables
        )
    ):
        raise ValueError("incomplete QR replica or sender plan")
    qr = []
    for r in range(64):
        c = r % 4
        k = query_rows[c][r // 4]
        base = qkv["allocations"][c][k]
        target = targets[r]
        if (
            target.buffer != base.tensor((10560,), DataType.UINT8).buffer
            or tuple(target.shapes) != (10560,)
            or DataType(target.dtype) != DataType.UINT8
            or target.byte_offset != base.tensor((10560,), DataType.UINT8).byte_offset
            or tuple(target.strides) != (1,)
        ):
            raise ValueError(f"wrong K226 QR delivery at rank {r}")
        pair = []
        for name, offset, width in (("qr_input", 0, 1280), ("qr_scales", 10240, 40)):
            view = front["outputs"][name]["operands"][c][k]
            tensor = view.tensor
            if (
                view.child != c
                or view.core != k
                or view.device != devices[c]
                or view.address is None
                or view.address.identity != base.identity
                or view.base != base.base + offset
                or not view.contiguous
                or view.nbytes != 8 * width
                or tuple(tensor.shapes) != (8, width)
                or DataType(tensor.dtype) != DataType.UINT8
            ):
                raise ValueError(f"incorrect {name} replica for logical rank {r}")
            batch.indirect_input(view)
            pair.append(view)
        qr.append(tuple(pair))
    return tuple(norm), tuple(qr)


def prepare(batch, inputs, front, *, scan_plan, device_ids, q_placement=None, group_ids=(3, 4), fused_q=False):
    devices = tuple(device_ids)
    require_die(batch.worker, devices)
    if tuple(group_ids) != (3, 4):
        raise ValueError("Indexer requires the HC and full-die Group leases")
    options = inputs["options"]
    active = _active(scan_plan, options, q_placement)
    norm, qr = _front(batch, front, devices)
    params = index_projection(inputs)
    return indexer_qw.prepare_rows(
        batch,
        dict(params, options=options, fused_q=fused_q),
        device_ids=devices,
        active=active,
        qr=qr,
        norm=norm,
        front=front,
        scan_plan=scan_plan,
        group_ids=group_ids,
    )
