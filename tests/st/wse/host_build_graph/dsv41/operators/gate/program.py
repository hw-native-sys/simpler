# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build and bind Gate for a caller-owned Worker and request batch."""

from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ..ffn.program import EXPERT_UP, expert_owners
from ..wo_input.program import device_id, encode_bf16, physical_core_words, placement_override

# ── Program Build ─────────────────────


def build_fields(*, build_dir, resident=False):
    """Compile standalone K238 once for registration across requests and placements."""
    compiler = KernelCompiler("wsesim")
    path = Path(__file__).parent / "kernels"
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    signature = [D.INOUT, D.INOUT, D.IN, D.INOUT, D.INOUT, D.INOUT] + [D.IN] * 3 + [D.SCALAR] * 9
    binary = compiler.compile_incore(
        str(path / "incore/t238_gate.cpp"),
        core_type="",
        build_dir=build_dir,
        extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
    )
    core = CoreCallable.build(signature=signature, binary=binary)
    # No injected pools. Only the 36 shared dispatch records carry host data into the output region.
    return ChipCallable.build(
        platform="wsesim",
        signature=[D.INOUT] * 120
        + [D.IN] * 167
        + [D.OUT] * 83
        + [D.INOUT] * 36
        + [D.SCALAR] * (26 if resident else 16),
        children=[(238, core)],
        func_name="gate_fields_entry",
        config_name="gate_fields_config",
        binary=compiler.compile_orchestration(
            "host_build_graph", str(path / "orchestration/orchestration.cpp"), build_dir=build_dir
        ),
    )


def draft_children(*, build_dir):
    """Build the Draft gate variant with its own block signature."""
    compiler = KernelCompiler("wsesim")
    root = Path(__file__).parent / "kernels/incore"
    target = Path(build_dir) / "238"
    target.mkdir(parents=True, exist_ok=True)
    gate = CoreCallable.build(
        signature=[D.IN] * 4 + [D.OUT] * 3 + [D.INOUT] + [D.SCALAR] * 2,
        binary=compiler.compile_incore(
            str(root / "t238_draft_gate.cpp"),
            core_type="",
            build_dir=target,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return [(238, gate)]


# ── Resource Planning ─────────────────


def _score_owners(inputs, owners):
    """Match HC shards locally first, assigning external shards to free ranks in rank order."""
    sources = inputs.get("sources")
    if sources is not None:
        cores = tuple(ep.core for ep in sources)
    else:
        hc = placement_override(inputs.get("stage_placements", {}).get("hc_ffn"))
        cores = tuple(hc[30 * (i % 4) + i // 4] if hc is not None else 36 * (i % 4) + i // 4 for i in range(80))
    if len(cores) != 80 or len(set(cores)) != 80:
        raise ValueError("Gate requires 80 distinct X sources")
    spare = iter(c for c in owners if c not in cores)
    return cores, tuple(c if c in owners else next(spare) for c in cores)


def selection_cores(inputs, owners):
    return _score_owners(inputs, owners)[1][:8]


def score_plan(inputs, owners, *, standalone=False):
    """Plan per-owner workspace and weights in standalone rank order or HC producer order."""
    weight, bias = inputs["gate"]
    weights = np.frombuffer(encode_bf16(np.asarray(weight).T), "<u2").reshape(5120, 384)
    bias = np.asarray(bias, "<f4").reshape(384).tobytes()
    local = standalone and "sources" not in inputs
    sources, scoring = (owners[:80], owners[:80]) if local else _score_owners(inputs, owners)
    scores = {core: i for i, core in enumerate(scoring)}
    records, sizes = {}, {}
    for rank, core in enumerate(owners):
        score = scores.get(core, 127)
        if score < 80:
            records[core] = weights[64 * score : 64 * (score + 1)].tobytes()
            if score < 8:
                records[core] += bias
        if inputs.get("graph_inputs"):
            continue
        root = rank in (0, 30, 60)
        size = 228992 if root else 226240 if rank == 90 else 18432
        if score < 80:
            size += 1024 * (core != sources[score]) + 12288 * 2 + 24576 + 3264 + 6464 * (score < 8)
        if root or rank in EXPERT_UP[3]:
            size += 81920
        if root and not inputs.get("publish_layer_output", False):
            size += 384
        sizes[core] = size
    return records, sizes


# ── Request Preparation ───────────────


def prepare_fields(batch, inputs, placement=None, *, group_ids=(0, 1), cleanup=None):
    """Borrow resident X through completion. A supplied cleanup holds dispatch through the expert Run."""
    if len(group_ids) != 2 or group_ids[0] == group_ids[1] or any(g not in range(8) for g in group_ids):
        raise ValueError("Gate requires two distinct groups")
    owners = expert_owners(placement=placement)
    data = dict(gate=(inputs["weights"], inputs["bias"]), options=inputs["options"], ep_mx=inputs["external_mx"])
    local = inputs["local"]
    sources = ()
    scoring = owners[:80]
    if isinstance(local, (tuple, list)) and local and isinstance(local[0], Endpoint):
        sources = data["sources"] = tuple(local)
        if any(ep.child or ep.nbytes != 1024 for ep in sources):
            raise ValueError("Gate requires 1024-byte X shards on one Device")
        _, scoring = _score_owners(data, owners)
    weights, sizes = score_plan(data, owners, standalone=True)
    args = TaskArgs()

    def add(core, size, tag, value):
        (ep,) = bind_field_group(batch, (core,), size, tag, value)
        args.add_tensor(ep.tensor(), tag)

    # Reset workspace for this request. Model and local X shards are read-only across replays.
    for core in owners:
        add(core, sizes[core], TensorArgType.INOUT, 0)
    for core in scoring:
        add(core, len(weights[core]), TensorArgType.INPUT, weights[core])
    if sources:
        for ep in sources:
            ep.protected_input(batch)
            args.add_tensor(ep.tensor(), TensorArgType.INPUT)
    else:
        for i, core in enumerate(scoring):
            add(core, 1024, TensorArgType.INPUT, encode_bf16(local[:, 64 * i : 64 * (i + 1)]))
    fields = bind_gate_fields(batch, data, placement, standalone=True, cleanup=cleanup)
    fields["sources"] = sources
    columns = fields["args"]
    for i in range(columns.tensor_count()):
        args.add_tensor(columns.tensor(i), columns.tag(i))
    for word in physical_core_words(owners):
        args.add_scalar(word)
    if sources:
        for word in physical_core_words(ep.core for ep in sources):
            args.add_scalar(word)
    args.add_scalar(group_ids[0] + 8 * group_ids[1])
    return args, fields


def bind_gate_fields(batch, inputs, placement=None, *, standalone=False, cleanup=None):
    """Bind the common Gate columns. FFN supplies X from HC and may retain selections for Combine."""
    owners = expert_owners(placement=placement)
    args = TaskArgs()
    output, mutable = TensorArgType.OUTPUT_EXISTING, TensorArgType.INOUT

    def add(cores, size, tag, data=None, shape=None, *, lifetime=None):
        group = bind_field_group(batch, cores, size, tag, data, shape, cleanup=lifetime)
        for ep in group:
            args.add_tensor(ep.tensor(shapes=shape), tag)
        return group

    requests = []
    for slot, data, shape in request_columns(inputs):
        (ep,) = add((owners[30 * slot],), len(data), TensorArgType.INPUT, data, shape)
        requests.append(ep)
    selection = add(
        owners[:8] if standalone and "sources" not in inputs else selection_cores(inputs, owners), 48, output
    )
    roots = owners[::30]
    pair = add(roots[:3], 128, output)
    selected = add(roots[:3], 384, output) if inputs.get("publish_layer_output", False) else ()
    dispatch = add(tuple(owners[r] for ranks in EXPERT_UP[:3] for r in ranks), 84616, output, lifetime=cleanup)
    # Shared lanes pack local X in the host's row order after broadcast. Count and map survive K238.
    shared = shared_dispatch(inputs)
    dispatch += add(tuple(owners[r] for r in EXPERT_UP[3]), 84616, mutable, shared, lifetime=cleanup)

    return dict(
        args=args, requests=tuple(requests), selection=selection, pair=pair, selected=selected, dispatch=dispatch
    )


# ── Results ───────────────────────────


def gate_outputs(fields, *, observe_dispatch=False):
    """Project logical observations without changing the owner or byte encoding."""
    result = dict(
        selected=tuple(ep.slice(0, 24) for ep in fields["selection"]),
        weights=tuple(ep.slice(24, 24) for ep in fields["selection"]),
    )
    start = 0
    for slot, members in enumerate(EXPERT_UP):
        prefix = f"slot{slot}_"
        group = fields["dispatch"][start : start + len(members)]
        start += len(members)
        result[prefix + "count"] = tuple(ep.slice(84480, 8) for ep in group)
        if observe_dispatch:
            result[prefix + "expert_input_q"] = tuple(ep.slice(0, 81920) for ep in group)
            result[prefix + "expert_input_s"] = tuple(ep.slice(81920, 2560) for ep in group)
        if slot < 3:
            result[prefix + "map"] = (group[0].slice(84488, 128),)
            pairs = fields["pair"][slot]
            for row in range(16):
                result[prefix + f"index_{row}"] = (pairs.slice(8 * row, 4),)
                result[prefix + f"weight_{row}"] = (pairs.slice(8 * row + 4, 4),)
    return result


# ── Private Implementation ────────────


def shared_dispatch(inputs):
    shared = bytearray(84616)
    shared[84480:84488] = (8).to_bytes(8, "little")
    shared[84488:84552] = np.asarray(inputs["options"]["slot_rows"][3], "<u4").tobytes()
    return bytes(shared)


def request_columns(inputs):
    routes = inputs["options"]["slot_rows"]
    if len(routes) != 4 or sorted(map(tuple, routes[3])) != [(0, t) for t in range(8)]:
        raise ValueError("expected three routed slots and all eight shared tokens")
    q, s = inputs["ep_mx"]
    if any(v.ndim != 3 or v.shape[-1] != width or v.dtype != np.uint8 for v, width in ((q, 5120), (s, 160))):
        raise ValueError("Gate external_mx requires 5120 code bytes and 160 scale bytes per row")
    columns = []
    for slot, rows in enumerate(routes[:3]):
        remote = [(r, t) for r, t in rows if r]
        if (len(rows), len(remote)) != ((2, 1), (2, 2), (1, 0))[slot]:
            raise ValueError("Gate request lengths differ from the C2 signature")
        columns.append((slot, np.asarray(rows, "<u4").tobytes(), (len(rows), 8)))
        if remote:
            for values, width in ((q, 5120), (s, 160)):
                columns.append((slot, b"".join(values[r, t].tobytes() for r, t in remote), (len(remote), width)))
    return columns


def bind_field_group(batch, cores, size, tag, data=None, shape=None, *, cleanup=None):
    """Release each SRAM field with its batch or the supplied cross-Run lifetime."""
    memory = batch.worker.device_memory()
    addresses = memory.alloc_local(cores, shape=(size,), dtype=DataType.UINT8)
    (batch if cleanup is None else cleanup).callback(memory.free_local, addresses)
    group = []
    device = device_id(batch.worker)
    for core, address in zip(cores, addresses, strict=True):
        ep = Endpoint(address, size, 0, core, device)
        tensor = ep.tensor(shapes=shape)
        role = {
            TensorArgType.INPUT: batch.input,
            TensorArgType.OUTPUT_EXISTING: batch.output,
            TensorArgType.INOUT: batch.workspace,
        }[tag]
        role(tensor, address=address, child=0, core=core, data=data)
        group.append(ep)
    return tuple(group)
