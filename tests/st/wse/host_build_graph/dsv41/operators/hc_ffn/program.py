# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Public compilation, registration and resident deployment interface."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, TaskArgs, TensorArgType, get_element_size
from simpler.task_interface import DataType as DT

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ..wo_input.program import (
    allocate_frames,
    device_id,
    encode_bf16,
    interleaved_owner,
    physical_core_id,
    placement_override,
    preparation,
)


class FlashCompiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return [*super()._sim_incore_compile_flags(core_type), "-DDSV41_LAYER_RMS_NORM_EPS=1e-20f"]


FN = 0
SCALE = 32768
BIAS = 32832
GAMMA = 32960
Z = 33088
FFN_COEFF = Z + 4096
NORM = FFN_COEFF + 768
FRAME_BYTES = NORM + 1024

FIELDS = (
    ("residual", 4096, (8, 4, 64), DT.BFLOAT16),
    ("attention", 1024, (8, 64), DT.BFLOAT16),
    ("coeff", 768, (8, 24), DT.FLOAT32),
)
OUTPUTS = (("post_z", Z, 4096), ("xffn", NORM, 1024), ("ffn_coeff", FFN_COEFF, 768))

_ORCHESTRATION = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"


@dataclass
class Program:
    core: object
    chip: object
    platform: str
    build_dir: Path

    @property
    def children(self):
        return [(234, self.core)]


# ── Program Build ─────────────────────


def wo_hc_children(*, build_dir, compensated_wo_a=True, compiled=None):
    from ..wo_input import program as pack  # noqa: PLC0415
    from ..wo_projection import program as wo  # noqa: PLC0415

    # Slot 101 binds either WO-A variant for the lifetime of this graph.
    root = Path(build_dir)
    return [
        (26, pack.build_field_core(build_dir=root / "pack")),
        (
            101,
            wo.build_field_core(build_dir=root / "projection", compensated_wo_a=compensated_wo_a, compiled=compiled),
        ),
        (234, build_field_core(build_dir=root / "hc")),
    ]


def build_fields(platform="wsesim", *, build_dir, pto_isa_root=None):
    core = build_field_core(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    compiler = FlashCompiler(platform)
    chip = ChipCallable.build(
        platform=platform,
        signature=[D.IN] * 80 + [D.INOUT] * 80 + [D.IN] * 240 + [D.OUT] * 240 + [D.SCALAR] * 81,
        func_name="field_entry",
        config_name="aicpu_orchestration_config",
        binary=compiler.compile_orchestration("host_build_graph", str(_ORCHESTRATION), build_dir=build_dir),
        children=[(234, core)],
    )
    return Program(core, chip, platform, Path(build_dir))


def build_field_core(platform="wsesim", *, build_dir, pto_isa_root=None, flash_norm=True):
    compiler = FlashCompiler(platform) if flash_norm else KernelCompiler(platform)
    root = Path(__file__).parent / "kernels"
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    return CoreCallable.build(
        signature=[D.IN, D.INOUT] + [D.IN] * 3 + [D.INOUT] * 3 + [D.SCALAR] * 9,
        binary=compiler.compile_incore(
            str(root / "incore/t234_hc_ffn.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


# ── Resource Planning ─────────────────


def _owners(inputs, pack_cores, placement=None):
    """Resolve WO reduction slots and HC ranks independently of the K26 producer order."""
    sites = inputs.get("stage_placements", {})
    base = tuple(30 * (i // 30) + i % 30 for i in range(120)) if placement is None else placement
    projection = sites.get("wo_projection", base)
    if inputs.get("rotated_wo"):
        layer = inputs["options"]["layer"]
        row = (*range(20, 30), *(10 + (j + 3 * layer) % 10 for j in range(10)), *range(10))
        projection = tuple(30 * region + core for region in range(4) for core in row)
    hc = sites.get("hc_ffn", base)
    ranks = _pack_ranks(pack_cores)
    slots = tuple(projection[30 * (r % 4) + r // 4] for r in range(80))
    owners = tuple(hc[30 * (r % 4) + r // 4] for r in range(80))
    selected = []
    for region in range(4):
        selected.extend(sorted(slots[region::4], key=lambda core: core not in ranks)[:16])
    assigned = {c: ranks[c] for c in selected if c in ranks}
    missing = sorted(set(range(64)) - set(assigned.values()))
    assigned.update(zip((c for c in selected if c not in ranks), missing, strict=True))
    return owners, slots, assigned


def wo_hc_plan(inputs, pack_cores, *, placement=None):
    """Concatenate projection and HC weights, then size the K26 and HC scratch slices per Core."""
    from ..wo_projection import program as wo  # noqa: PLC0415

    owners, slots, ranks = _owners(inputs, pack_cores, placement)
    if "wo" in inputs:
        projection = wo.encode_weights(inputs["wo"])
        hc = _encode_weights(inputs["ffn"])
    else:
        options = inputs["options"]
        projection = wo.encode_weights(wo.read_weights(options["capture_root"]))
        hc = _encode_weights(dict(native_root=options["native_root"]))
    weights = {core: wo.weight_record(projection, rank) for core, rank in ranks.items()}
    workspace = dict.fromkeys(pack_cores, 65536)
    for rank, core in enumerate(owners):
        weights[core] = weights.get(core, b"") + _weight_record(hc, rank)
        workspace[core] = workspace.get(core, 0) + 65536
    if inputs.get("publish_layer_output"):
        # Budget complete K26/WO handoffs on their actual owners, including any remote input staging.
        for core in pack_cores:
            workspace[core] += 41984
        for core in slots:
            budget = 150528 if core not in ranks else 314368 if core in pack_cores else 348160
            workspace[core] = workspace.get(core, 0) + budget
    return weights, workspace


def graph_fields(inputs, pack_cores):
    owners, _, _ = _owners(inputs, pack_cores)
    return {
        "HCFFN.post_z": dict.fromkeys(owners),
        "HCFFN.xffn": dict.fromkeys(owners),
        "HCFFN.ffn_coeff": dict.fromkeys(owners),
    }


def register_device(compiled, binding):
    return binding["worker"].register(compiled.chip)


# ── Request Preparation ───────────────


def bind_wo_hc_fields(batch, pack_cores, *, inputs=None):
    """Bind the 464 directly owned C2 roots in entry order."""
    from math import prod  # noqa: PLC0415

    args = TaskArgs()
    result = dict(args=args)
    cores, slots, ranks = _owners(inputs or {}, pack_cores)
    local = tuple(sorted(ranks))
    reduce = tuple(sorted(set(slots) - set(local)))
    # Pack and arenas follow physical core order. WO and HC results follow interleaved rank.
    for name, owners, shape, dtype, writable in (
        ("pack", tuple(sorted(pack_cores)), (41984,), DT.UINT8, False),
        ("local", local, (313344,), DT.UINT8, True),
        ("reduce", reduce, (149504,), DT.UINT8, True),
        ("attention", slots, (1024,), DT.UINT8, False)
        if set(pack_cores) - set(slots)
        else ("attention", slots, (8, 64), DT.BFLOAT16, False),
        ("post_z", cores, (8, 4, 64), DT.BFLOAT16, False),
        ("xffn", cores, (1024,), DT.UINT8, False),
        ("ffn_coeff", cores, (8, 24), DT.FLOAT32, False),
    ):
        size = prod(shape) * get_element_size(dtype)
        sizes = tuple(size + (33792 if name == "local" and core not in pack_cores else 0) for core in owners)
        addresses, _ = allocate_frames(batch, owners, sizes)
        endpoints = []
        for core, address, size in zip(owners, addresses, sizes, strict=True):
            extent = (size,) if name == "local" else shape
            view = batch.view(address.tensor(extent, dtype), child=0, core=core, address=address)
            if writable:
                batch.workspace(view, data=0)
                args.add_tensor(view.tensor, TensorArgType.INOUT)
            else:
                batch.output(view)
                args.add_tensor(view.tensor, TensorArgType.OUTPUT_EXISTING)
            endpoints.append(Endpoint(address, size, 0, core, view.device))
        result[name] = tuple(endpoints)
    return result


def prepare_fields(worker, inputs, *, device_ids=None, batch=None, placement=None, group_id=0):
    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("HC FFN requires one group in 0..7")
    device = device_id(worker, device_ids)
    projection = inputs.get("projection")
    values = encode(inputs)
    cores = tuple(physical_core_id(interleaved_owner(i), placement_override(placement)) for i in range(80))
    byte_records = projection is not None
    with preparation(worker, batch, projection) as active:
        records, _ = allocate_frames(active, cores, Z)
        workspace, _ = allocate_frames(active, cores, 65536)
        args = TaskArgs()
        for r, (addr, core) in enumerate(zip(records, cores, strict=True)):
            view = active.input(
                addr.tensor((Z,), DT.UINT8), child=0, core=core, address=addr, data=_weight_record(values, r)
            )
            args.add_tensor(view.tensor, TensorArgType.INPUT)
        ws = []
        for addr, core in zip(workspace, cores, strict=True):
            view = active.workspace(addr.tensor((65536,), DT.UINT8), child=0, core=core, address=addr, data=0)
            args.add_tensor(view.tensor, TensorArgType.INOUT)
            ws.append(view)
        # Borrow WO attention in rank order. The batch owns any cross-Run protection.
        if projection is not None:
            from ..wo_projection import program as wo  # noqa: PLC0415

            attention = wo.output_bindings(worker, projection)["attention_out"]
        hosts = {
            name: allocate_frames(active, cores, size)[0]
            for name, size, _, _ in FIELDS
            if name != "attention" or projection is None
        }
        sources = []
        masks = [0] * 80
        for r, core in enumerate(cores):
            col = slice(64 * r, 64 * (r + 1))
            for name, size, shape, dtype in FIELDS:
                if name == "attention" and projection is not None:
                    ep = attention[r]
                    if ep.nbytes != 1024 or ep.device_id != device:
                        raise ValueError("HC attention placement")
                    if projection["batch"] is active:
                        view = projection["outputs"][r]
                        active.indirect_input(view)
                    else:
                        view = ep.protected_input(active)
                    sources.append(view.tensor)
                    if ep.core != core:
                        masks[r] |= 2
                else:
                    addr = hosts[name][r]
                    data = values[name] if name == "coeff" else values[name][..., col].tobytes()
                    tensor = addr.tensor((size,), DT.UINT8) if byte_records else addr.tensor(shape, dtype)
                    view = active.input(tensor, child=0, core=core, address=addr, data=data)
                args.add_tensor(view.tensor, TensorArgType.INPUT)
        from contextlib import ExitStack  # noqa: PLC0415

        cleanup = ExitStack()
        active.callback(cleanup.close)
        outputs = {}
        for (name, _, size), (_, _, shape, dtype) in zip(OUTPUTS, FIELDS, strict=True):
            addresses, allocation = allocate_frames(active, cores, size)
            cleanup.callback(allocation.pop_all().close)
            outputs[name] = tuple(
                Endpoint(addr, size, 0, core, device) for core, addr in zip(cores, addresses, strict=True)
            )
            for addr, core in zip(addresses, cores, strict=True):
                tensor = addr.tensor((size,), DT.UINT8) if byte_records else addr.tensor(shape, dtype)
                view = active.output(tensor, child=0, core=core, address=addr)
                args.add_tensor(view.tensor, TensorArgType.OUTPUT_EXISTING)
        args.add_scalar(group_id)
        for core, mask, view in zip(cores, masks, ws, strict=True):
            args.add_scalar(core | (mask << 8) | (view.offset << 32))
        return dict(
            worker=worker,
            batch=active,
            outputs=outputs,
            cleanup=cleanup,
            device_ids=(device,),
            root_args=(args,),
            sources=sources,
            placement=tuple((0, c) for c in cores),
            rank_frames=[args.tensor(i) for i in range(80)],
            workspace={(0, c): view for c, view in zip(cores, ws, strict=True)},
        )


def encode(inputs):
    import numpy as np  # noqa: PLC0415

    values = _encode_weights(inputs)
    for name in ("residual", "attention", "coeff"):
        value = values[name]
        if isinstance(value, dict):
            value = value["endpoints"]
        if isinstance(value, Endpoint):
            value = (value,) * 80
        if isinstance(value, (tuple, list)) and value and isinstance(value[0], Endpoint):
            values[name] = tuple(value)
        elif name == "coeff":
            values[name] = np.asarray(value, "<f4").reshape(8, 24).tobytes()
        else:
            shape = (8, 4, 5120) if name == "residual" else (8, 5120)
            values[name] = np.frombuffer(encode_bf16(value), "<u2").reshape(shape)
    return values


# ── Execution ─────────────────────────


def launch_device(worker, handle, binding, config=None):
    """Return the pending Run. The caller waits before host reads or reuse of the batch."""
    if worker is not binding["batch"].worker:
        raise ValueError("expert binding belongs to another Worker")
    return binding["batch"].launch(handle, binding["root_args"][0], config)


# ── Results ───────────────────────────


def output_bindings(worker, binding):
    """Expose borrowed endpoints without waiting or transferring ownership."""
    if binding["worker"] is not worker:
        raise ValueError("HC outputs belong to a different Worker")
    return binding["outputs"]


def resident_outputs(binding, completion=None):
    return {
        name: dict(endpoints=values, completion=completion)
        for name, values in output_bindings(binding["worker"], binding).items()
    }


# ── Private Implementation ────────────


def _encode_weights(inputs):
    """Encode complete operands before slicing rank-local fields."""
    import numpy as np  # noqa: PLC0415

    values = dict(inputs)
    if "native_root" in values:
        root = Path(values["native_root"])
        values.update(
            fn=np.fromfile(root / "ffn-hc-950/fn.bin", "<f4").reshape(24, 4, 5120),
            scale=np.fromfile(root / "ffn-hc-950/scales.bin", "<f4"),
            bias=np.fromfile(root / "ffn-hc-950/base.bin", "<f4"),
            gamma=np.fromfile(root / "norm-a3-D105/gamma.bin", "<u2"),
        )
    fn = np.asarray(values["fn"], "<f4").view("<u4")
    rounded = np.where((fn & 0x7F800000) == 0x7F800000, fn, (fn + np.uint32(0x1000)) & np.uint32(0xFFFFE000)).view(
        "<f4"
    )
    padded = np.zeros((4, 5120, 32), "<f4")
    padded[:, :, :24] = rounded.transpose(1, 2, 0)
    values.update(
        fn=padded,
        scale=np.asarray(values["scale"], "<f4").reshape(3).tobytes(),
        bias=np.asarray(values["bias"], "<f4").reshape(24).tobytes(),
        gamma=np.frombuffer(encode_bf16(values["gamma"]), "<u2").reshape(5120),
    )
    return values


def _owner_cores():
    return tuple(physical_core_id(interleaved_owner(rank)) for rank in range(80))


def _pack_ranks(pack_cores):
    if len(pack_cores) != 64 or len(set(pack_cores)) != 64 or any(not 0 <= c < 120 for c in pack_cores):
        raise ValueError("K26 requires 64 distinct physical cores")
    return {core: 32 * ((i % 16) // 8) + 8 * (i // 16) + i % 8 for i, core in enumerate(pack_cores)}


def _weight_record(weights, rank):
    record = bytearray(Z)
    col = slice(64 * rank, 64 * (rank + 1))
    for start, payload in (
        (FN, weights["fn"][:, col, :].tobytes()),
        (SCALE, weights["scale"]),
        (BIAS, weights["bias"]),
        (GAMMA, weights["gamma"][col].tobytes()),
    ):
        record[start : start + len(payload)] = payload
    return bytes(record)
