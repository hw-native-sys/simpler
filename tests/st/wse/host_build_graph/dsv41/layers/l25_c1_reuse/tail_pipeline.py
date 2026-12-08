# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compose the validated native tail in the caller's existing layer Session.

No Worker is created here. Intermediate values only move through Session.transfer;
terminal downloads are confined to outputs(). All components are imported from the neighboring operator packages.
"""

import json
from pathlib import Path

import numpy as np
from simpler.task_interface import ChipCallable, DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.dsv41.common.layout import read_layout
from tests.st.wse.host_build_graph.dsv41.operators.ffn import program as ffn
from tests.st.wse.host_build_graph.dsv41.operators.gate import program as gate
from tests.st.wse.host_build_graph.dsv41.operators.hc_ffn import program as hc_ffn
from tests.st.wse.host_build_graph.dsv41.operators.wo_input import program as wo_input
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection import program as wo_projection
from tests.st.wse.host_build_graph.dsv41.reference.input_contracts import capture_rotation, route_capacity

MIB = 1024 * 1024

OFF = dict(
    HC=0,
    Projection=MIB,
    Packet=3 * MIB,
    Cache=4 * MIB,
    Attention=5 * MIB,
    WoInput=7 * MIB,
    WoProjection=8 * MIB,
    HcFfn=10 * MIB,
    Gate=11 * MIB,
    Ffn=12 * MIB,
)

LAYER_BYTES = 16 * MIB

GM_OFF = dict(wo=32 * MIB, hc_ffn=60 * MIB, gate=64 * MIB, ffn=68 * MIB)

FA_OUTPUT = 520192

FA_ROOTS = (0, 1, 3, 4, 30, 31, 33, 34, 60, 61, 63, 64, 90, 91, 93, 94)

FA_OWNERS = tuple(r for r in range(120) if r % 6 in (0, 1, 3, 4))

MODULE_FILES = ("wo_input", "wo_projection", "hc_ffn", "gate", "ffn")

_MODULES = dict(zip(MODULE_FILES, (wo_input, wo_projection, hc_ffn, gate, ffn)))


class _TailState:
    def __init__(self, session, capacity):
        self.session = session
        self.capacity = capacity
        self.executed = False


_STATE: dict[int, _TailState] = {}


def _components():
    if gate.P != ffn.P:
        raise ValueError("Gate and FFN must share one physical placement contract")
    if tuple(gate.EXPERT_UP) != tuple(ffn.source.EXPERT_UP):
        raise ValueError("Gate and FFN ordered owner sets differ")
    spans = [
        (OFF[key], OFF[key] + size)
        for key, size in [
            ("WoInput", wo_input.BYTES),
            ("WoProjection", wo_projection.BYTES),
            ("HcFfn", hc_ffn.L["ArenaBytes"]),
            ("Gate", gate.L["ArenaBytes"]),
            ("Ffn", ffn.L["ArenaBytes"]),
        ]
    ]
    if any(b > LAYER_BYTES for a, b in spans) or any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("Layer component SRAM extents overlap")
    return _MODULES


def build() -> dict[str, ChipCallable]:
    """Compile the same native callables used by standalone tests."""
    components = _components()
    programs = {}
    for component in ("wo_input", "wo_projection"):
        module = components[component]
        built = module.compile_all()
        if len(built) != len(module.STAGES):
            raise ValueError(f"{component} native entry count changed")
        programs.update((f"{component}.{stage}", program) for stage, program in zip(module.STAGES, built))
    for component in ("hc_ffn", "gate"):
        programs[component] = components[component].build()
    programs["ffn"] = ffn.build()
    return programs


def _dense(rank: int) -> tuple[int, int]:
    return rank % 4, rank // 4


def _put(arena: bytearray, offset: int, value, limit: int | None = None):
    raw = value if isinstance(value, bytes) else np.ascontiguousarray(value).tobytes()
    if offset < 0 or offset + len(raw) > len(arena) or (limit is not None and len(raw) > limit):
        raise ValueError("Private initializer exceeds its component field")
    arena[offset : offset + len(raw)] = raw


def _require_zero(arena, layout, names):
    for name in names:
        field = layout[name]
        if any(arena[field["offset"] : field["offset"] + field["bytes"]]):
            raise ValueError(f"Upstream-dependent field {name} was initialized with nonzero data")


def initialize(session):
    """Upload private inputs only; all fields awaiting device producers start zero."""
    components = _components()
    wi, wo, hc, gate, ffn = (components[n] for n in MODULE_FILES)
    inputs, opts = session.inputs, session.inputs.options

    capacity = route_capacity(opts)
    if capacity != 16:
        raise ValueError(f"Validated native Gate/FFN arenas require capacity16, got {capacity}")
    if len(session.memory) != 4 or any(len(row) != 30 for row in session.bases):
        raise ValueError("Layer tail requires four devices with thirty Core windows each")

    # The source layer passes forward resident rotation to an inverse WO kernel.
    # D96's stored sin has the opposite sign; no independent-run negative-sin shim.

    rotation = np.asarray(capture_rotation(opts), dtype="<f4")
    if rotation.shape != (8, 32, 2):
        raise ValueError("Original layer forward rotation must be FP32[8,32,2]")
    prefix = np.arange(9, dtype="<u4") * 4224
    capture = Path(opts["capture_root"])
    weights = dict(
        wa=np.memmap(capture / "D99/w_nz.bin", mode="r", dtype="u1", shape=(8, 32, 4096, 32)),
        sa=np.memmap(capture / "D99/w_scale.bin", mode="r", dtype="u1", shape=(8, 64, 1024, 2)),
        wb=np.memmap(capture / "D102/w_nz.bin", mode="r", dtype="u1", shape=(160, 8192, 32)),
        sb=np.memmap(capture / "D102/w_scale.bin", mode="r", dtype="u1", shape=(128, 5120, 2)),
        codes=np.zeros((8, 64, 512), np.uint8),
        scales=np.zeros((8, 64, 16), np.uint8),
    )
    hc_private = dict(
        native_root=opts["native_root"],
        residual=np.zeros((8, 4, 5120), "<u2"),
        attention=np.zeros((8, 5120), "<u2"),
        coeff=np.zeros((8, 24), "<f4"),
    )
    gate_private = dict(
        local=np.zeros((8, 5120), "<f4"),
        weights=inputs.gate[0],
        bias=inputs.gate[1],
        external=inputs.tensors["ep"].data,
        external_mx=inputs.ep_mx,
        options=opts,
    )
    # Empty input shards make the existing host packer initialize all pending
    # q/s/count bytes to zero while preserving the layer's actual weight callback.
    ffn_private = dict(
        options=dict(seed=opts.get("expert_seed", 41112)),
        expert_weights=inputs.expert_weights,
        shards=tuple((np.zeros((0, 5120), np.uint8), np.zeros((0, 160), np.uint8)) for _ in range(4)),
    )
    _STATE.pop(id(session), None)
    for rank in range(120):
        device, core = _dense(rank)
        arena = bytearray(wi.BYTES)
        if rank < 64:
            _put(arena, wi.OFF["Rotation"], rotation, 2048)
            _put(arena, wi.OFF["Prefix"], prefix, 36)
        session.upload(session.local(device, core, OFF["WoInput"]), bytes(arena))
        arena = wo.arena(rank, weights).tobytes() if rank < 64 else bytes(wo.BYTES)
        if any(arena[wo.LAYOUT["Codes"] : wo.LAYOUT["Scales"] + 1024]):
            raise ValueError("WO projection input must await device WO_input outputs")
        session.upload(session.local(device, core, OFF["WoProjection"]), arena)
        arena = hc.arena(hc_private, rank) if rank < 80 else bytes(hc.L["ArenaBytes"])
        _require_zero(arena, hc.L, ("Residual", "Attention", "Previous"))
        session.upload(session.local(device, core, OFF["HcFfn"]), bytes(arena))
        device, core = gate.P[rank]
        arena = gate.initialize(gate_private, rank)
        _require_zero(
            arena,
            gate.L,
            (
                "X",
                "Scores",
                "Selection",
                "FullX",
                "Table",
                "Count",
                "Map",
                "Pair",
                "RoutedQ",
                "RoutedS",
                "InputQ",
                "InputS",
            ),
        )
        session.upload(session.local(device, core, OFF["Gate"]), bytes(arena))
        arena = ffn.initialize(ffn_private, rank)
        _require_zero(arena, ffn.L, ("InputQ", "InputS", "InputCount", "FullQ", "FullS", "Output"))
        session.upload(session.local(device, core, OFF["Ffn"]), bytes(arena))
    _STATE[id(session)] = _TailState(session, capacity)


def _state(session):
    state = _STATE.get(id(session))
    if state is None or state.session is not session:
        raise RuntimeError("initialize(session) must complete before executing or reading the tail")
    return state


def _args(session, arena_offset, arena_bytes, core_count, gm_offset, gm_bytes, scalars):
    per_device = []
    for device in range(4):
        args = TaskArgs()
        for core in range(core_count):
            address = session.local(device, core, arena_offset)
            args.add_tensor(address.tensor(shapes=(arena_bytes,), dtype=DataType.UINT8), TensorArgType.INOUT)
        # Each address retains its own child DeviceMemory identity.
        gm = session.memory[device].get_base_addr(memory="global") + gm_offset
        args.add_tensor(gm.tensor(shapes=(gm_bytes,), dtype=DataType.UINT8), TensorArgType.INOUT)
        for scalar in scalars:
            args.add_scalar(int(scalar))
        per_device.append(args)
    return per_device


def _row(source, source_offset, destination, destination_offset, size, source_field, destination_field, owner):
    return dict(
        src_device=int(source[0]),
        src_core=int(source[1]),
        src_offset=int(source_offset),
        dst_device=int(destination[0]),
        dst_core=int(destination[1]),
        dst_offset=int(destination_offset),
        bytes=int(size),
        source_field=source_field,
        destination_field=destination_field,
        logical_owner=str(owner),
    )


def _execute_phases(session, component, prefix, offset, size, counts, gm, exchange, keys):
    for stage, name in enumerate(component.STAGES):
        for part, control in enumerate(component.phases(stage)):
            args = _args(session, offset, size, counts[stage], gm, exchange, [control])
            session.execute(f"{prefix}.{name}.phase{part}", keys[stage], args)


def execute(session):
    """Run source tail stages through their native communication phases and device bridges."""
    state = _state(session)
    if state.executed:
        raise RuntimeError("Tail already executed; reinitialize before another generation")
    components = _components()
    wi, wo, hc, gate, ffn = (components[n] for n in MODULE_FILES)
    required = {f"{name}.{stage}" for name in ("wo_input", "wo_projection") for stage in components[name].STAGES} | {
        "hc_ffn",
        "gate",
        "ffn",
    }
    if not required.issubset(session.handles):
        raise KeyError(f"Missing native tail handles: {sorted(required - session.handles.keys())}")

    rows = []
    for group, logical_root in enumerate(FA_ROOTS):
        column = group % 4 if group % 4 < 2 else group % 4 + 1
        rows.append(
            _row(
                (group // 4, column),
                OFF["Attention"] + FA_OUTPUT,
                _dense(logical_root),
                OFF["WoInput"] + wi.OFF["Fa"],
                32768,
                "c1_reuse_fa.Output BF16[32,512]",
                "wo_input.Fa BF16[32,512]",
                f"FA group{group} -> WO_input root{logical_root}",
            )
        )
    session.transfer("tail.fa_to_wo_input", rows)
    _execute_phases(
        session,
        wi,
        "wo_input",
        OFF["WoInput"],
        wi.BYTES,
        [24, 16, 16],
        GM_OFF["wo"],
        wi.GM_BYTES,
        [f"wo_input.{name}" for name in wi.STAGES],
    )

    rows = []
    for rank in range(64):
        for source_field, destination_field, size in (("Codes", "Codes", 32768), ("Scales", "Scales", 1024)):
            rows.append(
                _row(
                    _dense(rank),
                    OFF["WoInput"] + wi.OFF[source_field],
                    _dense(rank),
                    OFF["WoProjection"] + wo.LAYOUT[destination_field],
                    size,
                    f"wo_input.{source_field}",
                    f"wo_projection.{destination_field}",
                    rank,
                )
            )
    session.transfer("tail.wo_input_to_projection", rows)
    _execute_phases(
        session,
        wo,
        "wo_projection",
        OFF["WoProjection"],
        wo.BYTES,
        [16, 16, 16, 20],
        GM_OFF["wo"],
        wo.SHARED_BYTES,
        [f"wo_projection.{name}" for name in wo.STAGES],
    )

    hcl = json.loads((Path(hc_ffn.__file__).parents[1] / "hc_qa/kernels/layout.json").read_text())
    rows = []
    for rank in range(80):
        for source_offset, destination, size, name in [
            (OFF["HC"] + hcl["X"]["offset"], "Residual", 4096, "hc_qa.X"),
            (OFF["HC"] + hcl["Coefficients"]["offset"], "Previous", 768, "hc_qa.Coefficients"),
            (OFF["WoProjection"] + wo.LAYOUT["Output"], "Attention", 1024, "wo_projection.Output"),
        ]:
            rows.append(
                _row(
                    _dense(rank),
                    source_offset,
                    _dense(rank),
                    OFF["HcFfn"] + hc.L[destination]["offset"],
                    size,
                    name,
                    f"hc_ffn.{destination}",
                    rank,
                )
            )
    session.transfer("tail.front_and_wo_to_hc_ffn", rows)
    _execute_phases(
        session,
        hc,
        "hc_ffn",
        OFF["HcFfn"],
        hc.L["ArenaBytes"],
        [20] * len(hc.STAGES),
        GM_OFF["hc_ffn"],
        hc.EXCHANGE,
        ["hc_ffn"] * len(hc.STAGES),
    )

    rows = [
        _row(
            _dense(rank),
            OFF["HcFfn"] + hc.L["Norm"]["offset"],
            gate.P[rank],
            OFF["Gate"] + gate.L["X"]["offset"],
            1024,
            "hc_ffn.Norm",
            "gate.X",
            rank,
        )
        for rank in range(80)
    ]
    session.transfer("tail.hc_ffn_to_gate", rows)
    _execute_phases(
        session,
        gate,
        "gate",
        OFF["Gate"],
        gate.L["ArenaBytes"],
        [30] * len(gate.STAGES),
        GM_OFF["gate"],
        gate.EXCHANGE,
        ["gate"] * len(gate.STAGES),
    )

    rows = []
    for slot, members in enumerate(gate.EXPERT_UP):
        for rank in members:
            for source_field, destination_field, size in (
                ("InputQ", "InputQ", state.capacity * 5120),
                ("InputS", "InputS", state.capacity * 160),
                ("Count", "InputCount", 8),
            ):
                rows.append(
                    _row(
                        gate.P[rank],
                        OFF["Gate"] + gate.L[source_field]["offset"],
                        ffn.P[rank],
                        OFF["Ffn"] + ffn.L[destination_field]["offset"],
                        size,
                        f"gate.{source_field}",
                        f"ffn.{destination_field}",
                        f"slot{slot}/owner{rank}",
                    )
                )
    session.transfer("tail.gate_to_ffn", rows)
    for part, name in enumerate(ffn.PHASES):
        session.execute(
            f"ffn.{name}",
            "ffn",
            _args(
                session, OFF["Ffn"], ffn.L["ArenaBytes"], 30, GM_OFF["ffn"], ffn.EXCHANGE, [state.capacity, 2 * part]
            ),
        )
    state.executed = True


def outputs(session) -> dict[str, np.ndarray]:
    """Download the original 110 terminal fields after every device entry finishes."""
    state = _state(session)
    if not state.executed:
        raise RuntimeError("Terminal outputs cannot be read before execute(session) completes")
    components = _components()
    gate, ffn = components["gate"], components["ffn"]
    cap = state.capacity

    def read(endpoint, offset, size):
        return session.download(session.local(*endpoint, offset), size)

    cache_fields = read_layout(Path(hc_ffn.__file__).parents[1] / "window_cache/kernels/incore/layout.h")
    # Cache publication keeps default mod4 placement; only c1 uses FA identity.
    result = {
        "window": np.stack(
            [
                np.frombuffer(read(_dense(rank), OFF["Cache"] + cache_fields["Window"], 256 * 544), np.uint8)
                .copy()
                .reshape(256, 544)
                for rank in FA_OWNERS
            ]
        )
    }
    selected = np.stack(
        [
            np.frombuffer(read(gate.P[rank], OFF["Gate"] + gate.L["Selection"]["offset"], 48), np.uint8).copy()
            for rank in range(8)
        ]
    )
    result["selected"] = selected[:, :24].copy().reshape(8, 1, 24)
    result["weights"] = selected[:, 24:].copy().view("<f4").reshape(8, 1, 6)
    for slot, members in enumerate(gate.EXPERT_UP):
        prefix = f"slot{slot}_"
        result[prefix + "count"] = np.stack(
            [
                np.frombuffer(read(gate.P[rank], OFF["Gate"] + gate.L["Count"]["offset"], 8), np.uint8)
                .copy()
                .reshape(1, 8)
                for rank in members
            ]
        )
        down_root = ffn.source.DOWN_GROUPS[slot][0]
        raw = read(ffn.P[down_root], OFF["Ffn"] + ffn.L["Output"]["offset"] + slot * 16 * 5120 * 2, cap * 5120 * 2)
        bits = np.frombuffer(raw, "<u2").astype("<u4") << 16
        result[prefix + "result"] = bits.view("<f4").reshape(1, cap, 5120)
        if slot == 3:
            continue
        root = gate.P[members[0]]
        result[prefix + "map"] = (
            np.frombuffer(read(root, OFF["Gate"] + gate.L["Map"]["offset"], cap * 8), np.uint8)
            .copy()
            .reshape(1, cap, 8)
        )
        pair = (
            np.frombuffer(read(root, OFF["Gate"] + gate.L["Pair"]["offset"], cap * 8), np.uint8).copy().reshape(cap, 8)
        )
        for row in range(cap):
            result[prefix + f"index_{row}"] = pair[row, :4].copy().reshape(1, 1, 4)
            result[prefix + f"weight_{row}"] = pair[row, 4:].copy().view("<f4").reshape(1, 1, 1)
    if len(result) != 110:
        raise ValueError(f"Original L25 terminal contract has 110 fields, got {len(result)}")
    return result
