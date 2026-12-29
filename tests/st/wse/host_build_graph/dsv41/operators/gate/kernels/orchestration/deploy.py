# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind independent score shards and expert distribution lanes."""

import numpy as np
from simpler.task_interface import DataType

from .....common.deployment import EXPERT_UP, expert_owners
from .....common.ep2 import Ep2Config
from .....common.role_frames import Frame, reserve
from .....common.topology import device_id

FIELDS = (
    "x",
    "source",
    "weight",
    "scores",
    "score_peers",
    "bias",
    "scratch",
    "selection",
    "x_peers",
    "selection_peers",
    "full",
    "selected",
    "requests",
    "external_q",
    "external_s",
    "pair",
    "dispatch",
    "root",
    "shared",
)
ROLES = {rank: (slot, lane) for slot, members in enumerate(EXPERT_UP) for lane, rank in enumerate(members)}
PACKET_BYTES = 8 * (5120 + 160 + 8)


def _score_blocks(owners, sources):
    if not sources:
        return tuple(range(80))
    available = {owner: rank for rank, owner in enumerate(owners)}
    blocks = [None] * 80
    for score, source in enumerate(sources):
        blocks[score] = available.pop(source.core, None)
    fallback = iter(sorted(available.values()))
    return tuple(rank if rank is not None else next(fallback) for rank in blocks)


def _dispatch(plan, slot, lane, cap, routes, q, s, ep2_layer):
    role = (slot + 1) << 16 | lane << 19
    plan.output("dispatch", 8 + cap * 5288)
    if slot == 3 or not lane:
        plan.sizes["full"] = 81920
    if not lane:
        plan.table("x_peers", 80)
    rows = routes[slot]
    if slot == 3:
        # The shared row order is preset and independent of score selection.
        if lane:
            plan.table("shared", 1)
        plan.initialize_range("dispatch", 8 * 5120, bytes((cap - 8) * 5120))
        plan.initialize_range(
            "dispatch",
            cap * 5120 + 8 * 160,
            bytes((cap - 8) * 160)
            + (8).to_bytes(8, "little")
            + np.asarray(rows, "<u4").tobytes()
            + bytes((cap - 8) * 8),
        )
        return role
    if lane:
        plan.table("root", 1)
        return role
    plan.table("selection_peers", 8)
    plan.output("selected", 384)
    plan.output("pair", cap * 8)
    if ep2_layer is not None:
        # Layer-private TX, RX, then Ready. Initialize before either peer can send.
        plan.sizes["ep2"] = 2 * PACKET_BYTES + 4
        plan.initialize_range("ep2", 2 * PACKET_BYTES, bytes(4))
        return role | ((ep2_layer + 1) << 42)
    if rows:
        plan.put("requests", np.asarray(rows, "<u4").tobytes())
    remote = [(r, t) for r, t in rows if r]
    if remote:
        for name, data in (("external_q", q), ("external_s", s)):
            plan.put(name, b"".join(data[r, t].tobytes() for r, t in remote))
    if len(rows) >= 1 << 16:
        raise ValueError("Gate routed slot length exceeds the role field")
    return role | (len(rows) << 26)


def _sources(local, batch, device_ids, pending):
    sources = []
    if isinstance(local, tuple):
        if len(local) != 80:
            raise ValueError("Gate requires eighty X shards")
        for ep in local:
            if ep.device_id != device_ids[ep.child] or ep.nbytes != 1024:
                raise ValueError("Gate X physical mapping or extent")
            sources.append(
                (batch.view if pending else batch.input)(
                    ep.tensor(shapes=(8, 64), dtype=DataType.BFLOAT16),
                    child=ep.child,
                    core=ep.core,
                    address=ep.address if pending else None,
                )
            )
    return sources


def prepare(batch, inputs, device_ids, placement, pending):
    devices = (device_id(batch.worker, device_ids),)
    owners = expert_owners(placement=placement)
    routes = inputs["options"]["slot_rows"]
    if len(routes) != 4 or sorted(map(tuple, routes[3])) != [(0, t) for t in range(8)]:
        raise ValueError("expected three routed slots and all eight shared tokens")
    cap = 8 * ((max(map(len, routes[:3])) + 15) // 8)
    config = inputs.get("ep2_config")
    layer = None
    if config is not None:
        if not isinstance(config, Ep2Config) or config.peer == devices[0]:
            raise ValueError("Gate EP2 requires a distinct peer device ID")
        layer = config.layer
        expected = [(r, t) for r in range(2) for t in range(8)]
        if inputs["external_mx"] is not None or any(list(map(tuple, rows)) != expected for rows in routes[:3]):
            raise ValueError("Gate EP2 requires external_mx=None and ordered local then peer tokens")
        q = s = None
        external_rows = 0
    else:
        q, s = inputs["external_mx"]
        external_rows = len(q)
    local = inputs["xffn"]
    sources = _sources(local, batch, devices, pending)
    scores = _score_blocks(owners, sources)
    plans = tuple(Frame(FIELDS) for _ in owners)
    words = list(owners)
    for rank, plan in enumerate(plans):
        score = scores.index(rank) if rank in scores else 127
        words[rank] |= score << 8
        if score < 80:
            col = slice(64 * score, 64 * (score + 1))
            if sources:
                plan.table("source", 1)
                if owners[rank] != sources[score].core:
                    plan.sizes["x"] = 1024
            else:
                plan.put("x", local[:, col].tobytes())
            plan.put("weight", inputs["weights"][col].tobytes())
            plan.sizes["scores"] = 12288
            plan.table("score_peers", 80)
            if score < 8:
                plan.put("bias", inputs["bias"])
                plan.sizes["scratch"] = 6464
                plan.output("selection", 48)
        if rank in ROLES:
            words[rank] |= _dispatch(plan, *ROLES[rank], cap, routes, q, s, layer)
    result, static = reserve(batch, devices, owners, plans)
    if config is not None:
        config.workspace["gate", config.layer] = tuple(plans[members[0]].endpoint("ep2") for members in EXPERT_UP[:3])
    _tables(plans, scores, sources)
    static.retain(result["cleanup"])
    result.update(
        capacity=cap,
        words=words,
        scores=scores,
        external_rows=external_rows,
        ep2_config=config,
        sources=sources,
    )
    return result


def _tables(plans, scores, sources):
    score_plans = [plans[r] for r in scores]
    xs = []
    for i, plan in enumerate(score_plans):
        if sources:
            plan.peers("source", [sources[i]])
        xs.append(plan.view("x") if "x" in plan.sizes else sources[i])
    partials = [p.view("scores") for p in score_plans]
    for p in score_plans:
        p.peers("score_peers", partials)
    for slot, members in enumerate(EXPERT_UP):
        root = plans[members[0]]
        root.peers("x_peers", xs)
        if slot != 3:
            root.peers("selection_peers", [p.view("selection") for p in score_plans[:8]])
        for rank in members[1:]:
            if slot == 3:
                plans[rank].peers("shared", [root.view("full")])
            else:
                plans[rank].peers("root", [root.view("dispatch")])
