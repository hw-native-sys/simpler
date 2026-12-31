# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""FFN programs for caller-owned Workers.

Preset, expert and Draft callers register the ChipCallable, launch and wait
on the batch, then read results before closing it. Preset reuses one handle
across placements. Expert and Draft cases attach unregistration to the batch.
The resident Gate path registers at launch. L2 and L3 own the local tail and
submit it as part of the layer graph. Unconfirmed completion prevents
reuse of the batch and its borrowed inputs."""

from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ..hc_ffn import program as hc_ffn
from ..wo_input.program import (
    cores_for,
    device_id,
    encode_bf16,
    interleaved_owner,
    physical_core_id,
    physical_core_words,
    placement_override,
)

DOWN_GROUPS = tuple((root,) + tuple(block for block in range(80) if block != root) for root in (0, 30, 60)) + (
    (90,) + tuple(block for block in range(80, 120) if block != 90),
)
DOWN_WIDTHS = (64, 64, 64, 128)


LOCAL_TOKENS = 8


# ── Program Build ─────────────────────


def build_preset(*, build_dir):
    """Build K244 alone for four preloaded activation shards."""
    children = expert_children(build_dir=build_dir, preloaded=True)
    binary = KernelCompiler("wsesim").compile_orchestration(
        "host_build_graph", str(Path(__file__).parent / "kernels/orchestration/orchestration.cpp"), build_dir=build_dir
    )
    return ChipCallable.build(
        platform="wsesim",
        signature=[D.IN] * 120 + [D.INOUT] * 120 + [D.IN] * 196 + [D.INOUT] * 4 + [D.SCALAR] * 17,
        children=children,
        func_name="preset_experts_entry",
        config_name="preset_experts_config",
        binary=binary,
    )


def build_resident(*, build_dir):
    """Register K244 with resident Gate dispatch inputs and independently placed expert owners."""
    children = expert_children(build_dir=build_dir, preloaded=True)
    binary = KernelCompiler("wsesim").compile_orchestration(
        "host_build_graph", str(Path(__file__).parent / "kernels/orchestration/orchestration.cpp"), build_dir=build_dir
    )
    return ChipCallable.build(
        platform="wsesim",
        signature=[D.IN] * 120 + [D.INOUT] * 120 + [D.IN] * 108 + [D.INOUT] * 4 + [D.SCALAR] * 16,
        children=children,
        func_name="resident_experts_entry",
        config_name="resident_experts_config",
        binary=binary,
    )


def build_experts(*, build_dir, compensated_projection=False, keep=False):
    """Build Gate and projection together. The keep signature includes K136 residual outputs."""
    children = expert_children(build_dir=build_dir, compensated_projection=compensated_projection, keep=keep)
    binary = KernelCompiler("wsesim").compile_orchestration(
        "host_build_graph", str(Path(__file__).parent / "kernels/orchestration/orchestration.cpp"), build_dir=build_dir
    )
    return ChipCallable.build(
        platform="wsesim",
        signature=[D.IN] * 120
        + [D.INOUT] * 120
        + [D.IN] * 87
        + [D.OUT] * (86 if keep else 83)
        + [D.INOUT] * 36
        + [D.OUT] * 3
        + [D.INOUT]
        + ([D.OUT] * 240 + [D.IN] * 240 + [D.OUT] * 240 + [D.INOUT] * 80 if keep else []),
        children=children,
        func_name="expert_fields_entry",
        config_name="expert_fields_config",
        binary=binary,
    )


def build_draft_moe(*, build_dir):
    """Bind the three EP128 kernels to the standalone Draft entry."""

    ranks = 80
    root = Path(__file__).parent
    children = _compile_experts(
        build_dir,
        [
            (
                238,
                root.parent / "gate/kernels/incore/t238_draft_gate.cpp",
                [D.IN] * 4 + [D.OUT] * 3 + [D.INOUT] + [D.SCALAR] * 2,
            ),
            (244, root / "kernels/incore/t244_draft_ffn.cpp", [D.IN] * 4 + [D.OUT] * 2 + [D.INOUT]),
            (136, root / "kernels/incore/t136_draft_combine.cpp", [D.IN] * 7 + [D.OUT] * 2 + [D.SCALAR]),
        ],
    )
    binary = KernelCompiler("wsesim").compile_orchestration(
        "host_build_graph", str(Path(__file__).parent / "kernels/orchestration/orchestration.cpp"), build_dir=build_dir
    )
    return ChipCallable.build(
        platform="wsesim",
        signature=[D.OUT] * (4 * ranks)
        + [D.INOUT] * (2 * ranks)
        + [D.IN] * (6 * ranks)
        + [D.SCALAR] * (ranks // 8 + 2),
        children=children,
        func_name="draft_moe_entry",
        config_name="draft_moe_config",
        binary=binary,
    )


def expert_children(*, build_dir, compensated_projection=False, keep=False, preloaded=False, compiled=None):
    """Select standalone or nested kernels. Both projection variants occupy slot 244."""
    root = Path(__file__).parent
    gate_signature = (
        [D.INOUT, D.INOUT, D.IN, D.INOUT, D.INOUT, D.INOUT] + [D.INOUT] * int(keep) + [D.IN] * 3 + [D.SCALAR] * 5
    )
    leaves = []
    if not preloaded:
        leaves.append((238, root.parent / "gate/kernels/incore/t238_gate.cpp", gate_signature))
    projection = "t245_ffn_compensated.cpp" if compensated_projection else "t244_ffn.cpp"
    leaves.append((244, root / "kernels/incore" / projection, [D.INOUT, D.IN] + [D.INOUT] * 4 + [D.SCALAR] * 14))
    if keep:
        leaves.append((136, root / "kernels/incore/t136_combine.cpp", [D.INOUT] * 4 + [D.IN] * 8 + [D.SCALAR] * 16))
    children = _compile_experts(build_dir, leaves)
    if compiled is not None:
        compiled[244, compensated_projection] = dict(children)[244]
    return children


def local_tail_children(*, build_dir, compensated_wo_a=True, compensated_projection=False, keep=False, compiled=None):
    """Select WO and expert variants for a local result or a published activation."""
    return [
        *hc_ffn.wo_hc_children(build_dir=build_dir / "wo_hc", compensated_wo_a=compensated_wo_a, compiled=compiled),
        *expert_children(
            build_dir=build_dir / "experts", compensated_projection=compensated_projection, keep=keep, compiled=compiled
        ),
    ]


def draft_children(*, build_dir):
    """Build the Draft FFN variant with its own block signature."""
    compiler = KernelCompiler("wsesim")
    root = Path(__file__).parent / "kernels/incore"
    children = []
    for kernel, source, signature in (
        (244, "t244_draft_ffn.cpp", [D.IN] * 4 + [D.OUT] * 2 + [D.INOUT]),
        (136, "t136_draft_combine.cpp", [D.IN] * 7 + [D.OUT] * 2 + [D.SCALAR]),
    ):
        target = Path(build_dir) / str(kernel)
        target.mkdir(parents=True, exist_ok=True)
        core = CoreCallable.build(
            signature=signature,
            binary=compiler.compile_incore(
                str(root / source),
                core_type="",
                build_dir=target,
                extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            ),
        )
        children.append((kernel, core))
    return children


# ── Resource Planning ─────────────────


def weight_matrices(payload, *, slots=range(4)):
    cursor = 0
    matrices = []
    for slot in slots:
        pack = 1 if slot == 3 else 2
        fields = []
        for rows, cols in ((5120, 2304), (5120, 2304), (2304, 5120)):
            size = rows * cols // pack
            fields.append(np.frombuffer(payload, "u1", size, cursor).reshape(rows, cols // pack))
            cursor += size
            size = rows * cols // 32
            fields.append(np.frombuffer(payload, "u1", size, cursor).reshape(cols, rows // 32))
            cursor += size
        matrices.append(fields)
    if cursor != len(payload):
        raise ValueError("FFN weight encoding")
    return matrices


COMBINE_WORKSPACE_BYTES = 32768
RESIDENT_COMBINE_BUDGET = 33 * 1024
ROUTED_UP = tuple(tuple(range(30 * r, 30 * r + 24)) for r in range(3))
SHARED_UP = tuple(range(90, 120)) + tuple(30 * r + lane for r in range(3) for lane in (24, 25))
EXPERT_UP = (*ROUTED_UP, SHARED_UP)


def expert_owners(*, placement=None, remapped=False):
    """Map source ranks to balanced Core owners, keeping four expert roots apart.

    This Host binding has no source mathematical counterpart. Source rank order
    stays unchanged: 0..79 occupy twenty Cores per logical region and 80..119 ten more.
    The optional remap reverses all 120 physical Core owners, including roots.
    """
    placement = placement_override(placement)
    selected = {0: 0, 30: 1, 60: 2, 90: 3}
    counts = [1, 1, 1, 0]
    for rank in range(80):
        if rank not in selected:
            region = min(range(4), key=lambda value: (counts[value], value))
            selected[rank] = region
            counts[region] += 1
    counts[3] += 1
    for rank in range(80, 120):
        if rank not in selected:
            region = min(range(4), key=lambda value: (counts[value], value))
            selected[rank] = region
            counts[region] += 1
    next_core = [1] * 4
    result = []
    for rank in range(120):
        region = selected[rank]
        core = 0 if rank in (0, 30, 60, 90) else next_core[region]
        if core:
            next_core[region] += 1
        if remapped:
            core = 29 - core
        result.append(placement[30 * region + core] if placement is not None else 30 * region + core)
    return tuple(result)


def tail_plan(inputs, pack_cores):
    """Return WO/HC then Gate/FFN model images and scratch sizes for the layer to place."""
    return dict(wo=hc_ffn.wo_hc_plan(inputs, pack_cores), experts=expert_plan(inputs))


def _backbone_expert_kib(rank, selection):
    """Total Gate and expert budget for a co-located backbone rank."""
    if rank % 30 == 0:
        return 908 if rank < 90 else 825
    if selection:
        return 382
    if rank in SHARED_UP:
        return 459 if rank < 80 else 328
    if not any(rank in group for group in ROUTED_UP):
        return 292 if rank < 80 else 161
    return 376 if rank < 80 else 245


def expert_plan(inputs, placement=None):
    """Pack independent model constants by physical Core and size the two workspace slices."""
    from ..gate import program as gate  # noqa: PLC0415

    sites = inputs.get("stage_placements", {})
    gate_owners = expert_owners(placement=sites.get("gate", placement))
    owners = expert_owners(placement=sites.get("ffn", placement))
    model, sizes = gate.score_plan(inputs, gate_owners)
    keep = inputs.get("publish_layer_output", False)
    payload = dict(
        expert_weights=inputs["expert_weights"], options=dict(seed=inputs["options"].get("expert_seed", 41112))
    )
    if not inputs.get("graph_inputs"):
        return _pack_experts(payload, owners, model, sizes, 16, keep=keep, preloaded=False, dispatch_owners=gate_owners)
    if owners != gate_owners:
        raise ValueError("backbone requires co-located Gate and expert ranks")
    selection = gate.selection_cores(inputs, gate_owners)
    _pack_experts(payload, owners, model, None, 16, keep=keep, preloaded=False)
    sizes = {core: _backbone_expert_kib(rank, core in selection) * 1024 for rank, core in enumerate(owners)}
    return model, sizes


def draft_weight_shards(inputs):
    """Partition routed FP4 and shared FP8 weights in logical rank order."""
    slots = (0, 3)
    matrices = weight_matrices(encode_weights(inputs, slots=slots), slots=slots)
    result = []
    for rank in range(80):
        up = bytes(64)
        if rank < 60:
            if rank < 24:
                matrix, pack, start, width = matrices[0], 2, rank * 96, 96
            else:
                matrix, pack, start, width = matrices[1], 1, (rank - 24) * 64, 64
            up = b"".join(
                matrix[i][:, start // pack : (start + width) // pack].tobytes()
                + matrix[i + 1][start : start + width].tobytes()
                for i in (0, 2)
            )
        down = b"".join(
            matrix[4][:, rank * 64 // pack : (rank + 1) * 64 // pack].tobytes()
            + matrix[5][rank * 64 : (rank + 1) * 64].tobytes()
            for matrix, pack in zip(matrices, (2, 1), strict=True)
        )
        result.append((up, down))
    return result


def encode_weights(inputs, *, slots=range(4)):
    """Encode six complete logical matrices per source expert slot."""
    import numpy as np  # noqa: PLC0415

    weights = inputs["expert_weights"]
    seed = inputs.get("options", {}).get("seed", 41112)
    parts = []
    for slot in slots:
        for part in range(2):
            if slot == 3 and "shared_weights" in inputs:
                matrix, scales = inputs["shared_weights"]
                full = np.asarray(matrix)[:, 2304 * part : 2304 * (part + 1)].T
                scale = np.asarray(scales)[:, 2304 * part : 2304 * (part + 1)].transpose(1, 0, 2).reshape(2304, 160)
            else:
                panels = [weights(seed, slot, panel, part, 64, 5120) for panel in range(36)]
                full = np.concatenate([panel[0] for panel in panels])
                scale = np.concatenate([panel[1] for panel in panels])
            parts.extend((encode_weight(full, slot), np.asarray(scale, "u1").tobytes()))
        boundaries = down_partition(False)
        panels = [
            weights(seed, slot, panel, 2, int(last - first), 2304)
            for panel, (first, last) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True))
        ]
        parts.extend(
            (
                encode_weight(np.concatenate([panel[0] for panel in panels]), slot),
                np.concatenate([panel[1] for panel in panels]).astype("u1", copy=False).tobytes(),
            )
        )
    return b"".join(parts)


def encode_weight(weight, slot):
    transposed = weight.T.copy()
    if slot < 3:
        return (transposed[:, ::2] | (transposed[:, 1::2] << 4)).tobytes()
    return transposed.tobytes()


def down_partition(revised):
    import numpy as np  # noqa: PLC0415

    tiles = np.arange(37)
    if revised:
        return (160 * np.minimum(tiles, 32)).astype("<u4")
    return (16 * (320 * tiles // 36)).astype("<u4")


# ── Request Preparation ───────────────


def prepare_preset(batch, inputs, placement=None, *, group_ids=(0,)):
    """Bind one placement for replay. The returned hidden views borrow the batch workspace."""
    if (
        not isinstance(group_ids, (tuple, list))
        or len(group_ids) != 1
        or type(group_ids[0]) is not int
        or group_ids[0] not in range(8)
    ):
        raise ValueError("FFN requires one group in 0..7")
    from ..gate.program import bind_field_group  # noqa: PLC0415

    shards = inputs["shards"]
    cap = inputs.get("capacity", 8 * ((max(1, *(len(q) for q, _ in shards)) + 7) // 8))
    if type(cap) is not int or cap <= 0 or cap % 8 or len(shards) != 4:
        raise ValueError("FFN requires positive multiple-of-eight capacity")
    owners = expert_owners(
        placement=placement_override(placement), remapped=inputs.get("options", {}).get("remapped", False)
    )
    weights, sizes = _pack_experts(inputs, owners, {}, dict.fromkeys(owners, 0), cap, keep=False, preloaded=True)
    args = TaskArgs()

    def add(core, size, tag, data):
        (ep,) = bind_field_group(batch, (core,), size, tag, data)
        args.add_tensor(ep.tensor(), tag)
        return ep

    # Batch exit uploads weights and clears scratch once per placement.
    for core in owners:
        add(core, len(weights[core]), TensorArgType.INPUT, weights[core])
    ws = [add(core, sizes[core], TensorArgType.INOUT, 0) for core in owners]

    # Up members receive padded MX32 rows and a count. Down-only members need just the count.
    fields = {}
    counts = []
    for slot, ((q, s), members) in enumerate(zip(shards, EXPERT_UP, strict=True)):
        rows = len(q)
        if rows > cap or q.shape != (rows, 5120) or s.shape != (rows, 160):
            raise ValueError("invalid preset activation")
        counts.append(rows.to_bytes(8, "little"))
        data = (
            np.asarray(q, "u1").tobytes().ljust(cap * 5120, b"\0")
            + np.asarray(s, "u1").tobytes().ljust(cap * 160, b"\0")
            + counts[-1]
        )
        for rank in members:
            add(owners[rank], len(data), TensorArgType.INPUT, data)

        # The first twenty members expose complete hidden codes and scales in K244 scratch.
        for suffix, width in (("q", 2304), ("s", 72)):
            result = []
            for rank in members[:20]:
                offset = 21504 + cap * (10240 if rank % 30 == 0 else 5120)
                offset += (cap * (66 if slot == 3 else 99) + 63) // 64 * 64
                offset += cap * (2376 * (slot % 3) + (2304 if suffix == "s" else 0))
                result.append(ws[rank].slice(offset, cap * width))
            fields[f"slot{slot}_expert_full_{suffix}"] = tuple(result)
    for rank, core in enumerate(owners):
        data = b"".join(counts[i] for i, group in enumerate(DOWN_GROUPS) if rank in group and rank not in EXPERT_UP[i])
        if data:
            add(core, len(data), TensorArgType.INPUT, data)

    # Replay reuses these roots. K244 clears unused hidden and result rows on every Run.
    for slot, core in enumerate(owners[::30]):
        fields[f"slot{slot}_result"] = (add(core, cap * 10240, TensorArgType.INOUT, 0),)
    for word in physical_core_words(owners):
        args.add_scalar(word)
    args.add_scalar(cap)
    args.add_scalar(group_ids[0])
    return args, fields, cap


def prepare_resident(batch, inputs, gate_fields, placement=None, *, group_ids=(0,)):
    """Borrow the 108 dispatch records until this batch completes, including external origins."""
    if (
        not isinstance(group_ids, (tuple, list))
        or len(group_ids) != 1
        or type(group_ids[0]) is not int
        or group_ids[0] not in range(8)
    ):
        raise ValueError("FFN requires one group in 0..7")
    from ..gate.program import bind_field_group  # noqa: PLC0415

    owners = expert_owners(placement=placement)
    sources = expert_owners()
    cap = 16
    model, sizes = _pack_experts(inputs, owners, {}, {}, cap, keep=False, preloaded=False, dispatch_owners=sources)
    args = TaskArgs()

    def add(core, size, tag, data):
        (ep,) = bind_field_group(batch, (core,), size, tag, data)
        args.add_tensor(ep.tensor(), tag)
        return ep

    for c in owners:
        add(c, len(model[c]), TensorArgType.INPUT, model[c])
    scratch = [add(c, sizes[c], TensorArgType.INOUT, 0) for c in owners]
    fields = {}
    dispatch = gate_fields["dispatch"]
    for ep, b in zip(dispatch, (r for group in EXPERT_UP for r in group), strict=True):
        if ep.core != sources[b] or ep.nbytes != 84616 or ep.device_id != device_id(batch.worker):
            raise ValueError("resident Gate dispatch does not match the source rank")
        view = batch.input(ep.tensor(), child=0, core=ep.core)
        args.add_tensor(view.tensor, TensorArgType.INPUT)
    for slot, members in enumerate(EXPERT_UP):
        for suffix, width in (("q", 2304), ("s", 72)):
            rows = []
            for b in members[:20]:
                offset = 21504 + cap * (10240 if b % 30 == 0 else 5120)
                offset += (cap * (66 if slot == 3 else 99) + 63) // 64 * 64
                offset += cap * (2376 * (slot % 3) + (2304 if suffix == "s" else 0))
                rows.append(scratch[b].slice(offset, cap * width))
            fields[f"slot{slot}_expert_full_{suffix}"] = tuple(rows)
        fields[f"slot{slot}_result"] = (add(owners[30 * slot], cap * 10240, TensorArgType.INOUT, 0),)
    for word in physical_core_words(owners):
        args.add_scalar(word)
    args.add_scalar(group_ids[0])
    return args, fields, cap


def prepare_experts(batch, inputs):
    """Bind standalone Gate inputs and results, including Combine fields for the keep signature."""
    from ..gate.program import bind_field_group  # noqa: PLC0415

    weights, sizes = expert_plan(inputs)
    owners = expert_owners()
    args = TaskArgs()
    # Model images and zeroed scratch occupy distinct blocks in the batch, each in owner order.
    for core in owners:
        (ep,) = bind_field_group(batch, (core,), len(weights[core]), TensorArgType.INPUT, weights[core])
        args.add_tensor(ep.tensor(), TensorArgType.INPUT)
    for core in owners:
        (ep,) = bind_field_group(batch, (core,), sizes[core], TensorArgType.INOUT, 0)
        args.add_tensor(ep.tensor(), TensorArgType.INOUT)

    # Standalone Gate reads 80 BF16 shards of width 64 from the request.
    for i in range(80):
        shard = encode_bf16(inputs["xffn"][:, 64 * i : 64 * (i + 1)])
        (ep,) = bind_field_group(batch, (30 * (i % 4) + i // 4,), 1024, TensorArgType.INPUT, shard)
        args.add_tensor(ep.tensor(), TensorArgType.INPUT)

    fields = bind_expert_fields(batch, inputs)
    columns = fields["args"]
    for i in range(columns.tensor_count()):
        args.add_tensor(columns.tensor(i), columns.tag(i))

    if fields["packed"]:
        _bind_combine_fields(batch, inputs, args, fields)
    return args, fields


def draft_inputs(inputs):
    """Validate the request and encode one immutable model record per Draft rank."""
    ROWS, QUERIES, HIDDEN = 8, 7, 5120
    local = inputs["local_expert"]
    q, s = inputs["external"]
    ids = inputs["remote_ids"]
    if (
        type(local) is not int
        or not 0 <= local < 128
        or len(q) > ROWS - QUERIES
        or q.shape != (len(q), HIDDEN)
        or s.shape != (len(q), 160)
        or q.dtype != np.uint8
        or s.dtype != np.uint8
    ):
        raise ValueError("Draft EP rank or MX32 request exceeds dispatch capacity")
    if (
        inputs["gate_weight"].shape != (128, HIDDEN)
        or inputs["bias"].shape != (128,)
        or inputs["remote"].shape != (ROWS, 3, HIDDEN)
        or ids.shape != (ROWS, 3)
    ):
        raise ValueError("Draft MoE layer shape")
    if (
        ids.dtype != np.int32
        or np.any(ids < -1)
        or np.any(ids >= 128)
        or np.any(ids == local)
        or np.any(ids[QUERIES:] != -1)
    ):
        raise ValueError("Draft remote expert IDs")
    for row in ids[:QUERIES]:
        if len(np.unique(row[row >= 0])) != np.count_nonzero(row >= 0):
            raise ValueError("duplicate remote expert for a Draft token")

    bias = inputs["bias"].astype("<f4", copy=False).tobytes()
    external = q.tobytes() + s.tobytes() if len(q) else bytes(5280)
    weights = draft_weight_shards(inputs)
    records = tuple(
        encode_bf16(inputs["gate_weight"][:, r * 64 : (r + 1) * 64].T) + bias + b"".join(weight)
        for r, weight in enumerate(weights)
    )
    return records, external, ids


def prepare_draft_inputs(batch, inputs, *, placement=None):
    weights, external, ids = draft_inputs(inputs)
    cores = cores_for(80, placement)
    binding = dict(cores=cores, local=inputs["local_expert"], requests=len(inputs["external"][0]), _ids=ids)
    root = []
    bind = bind_draft_shards(batch, binding, root)
    down = 64 * (1152 + 72 + 2304 + 72)
    bind(
        ("gate_w", "bias", "up_w", "down_w"),
        lambda r: (16384, 512, len(weights[r]) - 16896 - down, down),
        batch.input,
        weights.__getitem__,
    )
    bind(("external",), (5280,), batch.input, external)
    bind(
        ("remote", "remote_ids"),
        (3 * 1024, 96),
        batch.input,
        lambda r: encode_bf16(inputs["remote"][:, :, r * 64 : (r + 1) * 64]) + ids.tobytes(),
    )
    binding["inputs"] = tuple(root)
    return binding


def tail_graph_fields(inputs):
    """Return initialized rows and output owners, in the same rank order as bind_graph."""
    from ..gate import program as gate  # noqa: PLC0415

    fields = {}
    owners = expert_owners(placement=inputs.get("stage_placements", {}).get("gate"))
    names = ("requests", "external_q", "external_s") * 2 + ("requests",)
    for name, (slot, data, _) in zip(names, gate.request_columns(inputs), strict=True):
        fields[f"Gate.{name}[{slot}]"] = {owners[30 * slot]: data}
    fields["Gate.selection"] = dict.fromkeys(gate.selection_cores(inputs, owners))
    experts = expert_owners(placement=inputs.get("stage_placements", {}).get("ffn"))
    if inputs.get("graph_inputs"):
        fields["Gate.requests[3]"] = {owners[90]: np.asarray(inputs["options"]["slot_rows"][3], "<u4").tobytes()}
    else:
        fields["Gate.dispatch.shared"] = dict.fromkeys((owners[r] for r in SHARED_UP), gate.shared_dispatch(inputs))
        fields["Gate.pair"] = dict.fromkeys(owners[::30][:3])
        fields["Gate.selected"] = dict(fields["Gate.pair"])
        fields["Gate.dispatch.routed"] = dict.fromkeys(owners[r] for ranks in EXPERT_UP[:3] for r in ranks)
        fields["FFN.output.routed"] = dict.fromkeys(experts[::30][:3])
        fields["FFN.output.shared"] = {experts[90]: bytes(163840)}
        fields["FFN.local.routed"] = dict.fromkeys(experts[:80])
        fields["FFN.local.shared"] = dict.fromkeys(experts[80:])
        fields["FFN.packed.routed"] = dict.fromkeys(experts[:80])
    fields["FFN.packed.shared"] = dict.fromkeys(experts[80:])
    return fields


def prepare_tail(batch, inputs, pack_cores):
    """Reserve batch-owned fields through local results. The layer graph connects HC's xffn to Gate."""
    return dict(
        wo=hc_ffn.bind_wo_hc_fields(batch, pack_cores, inputs=inputs), experts=bind_expert_fields(batch, inputs)
    )


def bind_expert_fields(batch, inputs, placement=None):
    """Append result targets to Gate fields in Entry order. The enclosing batch owns all allocations."""
    from ..gate import program as gate  # noqa: PLC0415

    sites = inputs.get("stage_placements", {})
    fields = gate.bind_gate_fields(batch, inputs, sites.get("gate", placement))
    args = fields["args"]
    owners = expert_owners(placement=sites.get("ffn", placement))
    roots = owners[::30]
    output, mutable = TensorArgType.OUTPUT_EXISTING, TensorArgType.INOUT

    def add(cores, size, tag, data=None):
        group = gate.bind_field_group(batch, cores, size, tag, data)
        for ep in group:
            args.add_tensor(ep.tensor(), tag)
        return group

    # K244 writes all four results. The batch pre-zeros the entire shared root, including its last eight rows.
    results = add(roots[:3], 163840, output) + add(roots[3:], 163840, mutable, 0)

    # K244 also produces local and token-packed shards when Gate exports selections for Combine.
    local = packed = ()
    if fields["selected"]:
        local = add(owners[:80], 6144, output) + add(owners[80:], 4096, output)
        packed = add(owners[:80], 3072, output) + add(owners[80:], 2048, output)
    fields.update(local=local, packed=packed, output=results)
    return fields


# ── Results ───────────────────────────


def expert_outputs(fields):
    """Borrow Gate views and four result roots for readback after the enclosing Run succeeds."""
    from ..gate import program as gate  # noqa: PLC0415

    result = gate.gate_outputs(fields)
    for slot, ep in enumerate(fields["output"]):
        result[f"slot{slot}_result"] = (ep,)
    return result


# ── Private Implementation ────────────


def _compile_experts(build_dir, leaves):
    compiler = KernelCompiler("wsesim")
    children = []
    for kernel, source, signature in leaves:
        folder = Path(build_dir) / str(kernel)
        folder.mkdir(parents=True, exist_ok=True)
        binary = compiler.compile_incore(
            str(source),
            core_type="",
            build_dir=folder,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        )
        children.append((kernel, CoreCallable.build(signature=signature, binary=binary)))
    return children


def _pack_experts(payload, owners, model, sizes, capacity, *, keep, preloaded, dispatch_owners=None):
    matrices = weight_matrices(encode_weights(payload))
    for rank, core in enumerate(owners):
        pieces = [model.get(core, b"")]
        if sizes is not None:
            size = 21504 + capacity * (10240 if rank % 30 == 0 else 5120)
        for slot, members in enumerate(EXPERT_UP):
            if rank not in members:
                continue
            if sizes is not None and dispatch_owners is not None and all(core != dispatch_owners[b] for b in members):
                size += (capacity * 5280 + 8 + 8 * capacity * keep + 63) // 64 * 64
            width = 2304 // len(members)
            start = members.index(rank) * width
            pack = 1 if slot == 3 else 2
            for w, scale in (matrices[slot][:2], matrices[slot][2:4]):
                pieces.extend(
                    [w[:, start // pack : (start + width) // pack].tobytes(), scale[start : start + width].tobytes()]
                )
            if sizes is not None:
                size += (capacity * (66 if slot == 3 else 99) + 63) // 64 * 64
        for slot, group in enumerate(DOWN_GROUPS):
            if rank not in group:
                continue
            width = DOWN_WIDTHS[slot]
            start = (sorted(group) if keep else group).index(rank) * width
            pack = 1 if slot == 3 else 2
            w, scale = matrices[slot][4:]
            pieces.extend(
                [w[:, start // pack : (start + width) // pack].tobytes(), scale[start : start + width].tobytes()]
            )
            if sizes is None:
                continue
            size += capacity * 2376
            if not preloaded and rank not in EXPERT_UP[slot]:
                size += 192 if keep else 64
            if not keep:
                size += width * capacity * 2
        model[core] = b"".join(pieces)
        if sizes is not None:
            sizes[core] = sizes.get(core, 0) + size
    return model, sizes


def _bind_combine_fields(batch, inputs, args, fields):
    from ..gate.program import bind_field_group  # noqa: PLC0415

    # Each hidden owner receives the complete coefficients and its own residual and EP columns.
    cores = tuple(physical_core_id(interleaved_owner(i)) for i in range(80))
    for name, size in (("post_z", 4096), ("ffn_coeff", 768), ("remote", 3072)):
        fields[name] = []
        for i, core in enumerate(cores):
            data = inputs[name]
            payload = (
                np.asarray(data, "<f4").tobytes()
                if name == "ffn_coeff"
                else encode_bf16(data[..., 64 * i : 64 * (i + 1)])
            )
            (ep,) = bind_field_group(batch, (core,), size, TensorArgType.INPUT, payload)
            args.add_tensor(ep.tensor(), TensorArgType.INPUT)
            fields[name].append(ep)

    for name, size in (("x", 4096), ("pre_mix", 128), ("landing", 1024), ("combine_ws", COMBINE_WORKSPACE_BYTES)):
        tag = TensorArgType.INOUT if name == "combine_ws" else TensorArgType.OUTPUT_EXISTING
        fields[name] = bind_field_group(batch, cores, size, tag)
        for ep in fields[name]:
            args.add_tensor(ep.tensor(), tag)


def bind_draft_shards(batch, binding, root):
    worker = batch.worker
    device = device_id(worker)
    memory = worker.device_memory()
    cores = binding["cores"]

    # Adjacent public operands share one standalone Root argument. Each block receives
    # its exact slice, also used directly when this segment is part of a larger graph.
    def bind(names, sizes, role, payload=None):
        parts = []
        for first, last in ((0, 24), (24, 60), (60, 80)):
            lengths = sizes(first) if callable(sizes) else sizes
            total = sum(lengths)
            addresses = memory.alloc_local(cores[first:last], shape=(total,), dtype=DataType.UINT8)
            batch.callback(memory.free_local, addresses)
            for rank, address in enumerate(addresses, first):
                ep = Endpoint(address, total, 0, cores[rank], device)
                data = payload(rank) if callable(payload) else payload
                role(ep.tensor(), address=address, child=0, core=ep.core, data=data)
                parts.append(ep)
                offset = 0
                for name, length in zip(names, lengths, strict=True):
                    binding.setdefault(name, []).append(ep.slice(offset, length))
                    offset += length
        root.append(tuple(parts))
        for name in names:
            binding[name] = tuple(binding[name])

    return bind
