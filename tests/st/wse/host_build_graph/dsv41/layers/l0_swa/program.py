# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Prepare one sliding-window layer and submit its complete graph on the executing Worker."""

from dataclasses import dataclass, field
from math import prod
from pathlib import Path
from types import MappingProxyType

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, DataType, TaskArgs, TensorArgType, get_element_size
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...operators.engram import program as engram
from ...operators.ffn import program as ffn
from ...operators.mla_prolog import program as mla
from ...operators.sparse_attn import program as attention

_CORES = tuple(36 * (o // 30) + o % 30 for o in range(120))
_DENSE = tuple(36 * (r % 4) + r // 4 for r in range(80))
_FA = tuple(36 * (t // 2) + 3 * (t % 2) + h + 6 * lane for t in range(8) for h in range(2) for lane in range(5))
_WINDOW = tuple(sorted(_FA))
_QUERY = (tuple(range(16)),) * 4
_KV = (tuple(range(20, 30)),) * 4


# ── Program Build ─────────────────────


def build(*, build_dir, with_engram=False):
    root = Path(build_dir)
    root.mkdir(parents=True, exist_ok=True)
    children = checked_children(
        [
            *mla.mla_children(build_dir=root / "front", compensated=False),
            *attention.fa_children(build_dir=root / "fa", c2_reuse=False, swa=True),
            *ffn.local_tail_children(build_dir=root, compensated_wo_a=False),
            *(engram.engram_children(build_dir=root / "engram") if with_engram else []),
        ]
    )
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler("wsesim").compile_orchestration("host_build_graph", str(source), build_dir=str(root))
    return binary, children


def checked_children(children):
    """Deduplicate the actual Core ABI and binary by submitted function ID."""
    import ctypes  # noqa: PLC0415

    from simpler.task_interface import ArgDirection  # noqa: PLC0415

    unique = {}
    fingerprints = {}
    signatures = {}
    for child_id, child in children:
        if type(child_id) is not int or not 0 <= child_id < 2048:
            raise ValueError("native child ID outside the Chip callable range")
        if not 0 <= child.sig_count <= 32:
            raise ValueError(f"native child ID {child_id} exceeds the Core argument limit")
        signature = tuple(child.sig(i) for i in range(child.sig_count))
        scalars = signature.count(ArgDirection.SCALAR)
        if scalars > 16:
            raise ValueError(f"native child ID {child_id} exceeds the Core scalar limit")
        if ArgDirection.SCALAR in signature[: child.sig_count - scalars]:
            raise ValueError(f"native child ID {child_id} requires Tensor arguments before scalars")
        image = ctypes.string_at(child.buffer_ptr(), child.buffer_size())
        if child_id in unique and (fingerprints[child_id] != image or signatures[child_id] != signature):
            raise ValueError(f"native child ID {child_id} has different ABI or binary")
        unique.setdefault(child_id, child)
        fingerprints[child_id] = image
        signatures[child_id] = signature
    return sorted(unique.items())


# ── Resource Planning ─────────────────


@dataclass
class Binding:
    worker: object
    built: tuple
    batch: SramBinding
    stages: dict
    layout: dict
    args: TaskArgs
    placements: dict
    layer: int
    roots: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    runs: list = field(default_factory=list)

    @property
    def completion(self):
        return self.runs[-1]


def reclamation_pending(worker):
    """An unconfirmed SRAM close retains the batch and its registration until teardown."""
    return getattr(worker, "_dsv41_pending", None) is not None


def quarantined(worker):
    return reclamation_pending(worker) or bool(getattr(worker, "_dsv41_lost_registration", ()))


def _require_available(worker):
    if reclamation_pending(worker):
        raise RuntimeError("unconfirmed SWA reclamation requires Worker teardown")
    if quarantined(worker):
        raise RuntimeError("unconfirmed SWA registration requires Worker teardown")


def plan_fields(inputs, query, kv, pack):
    plans = dict(mla=mla.mla_plan(inputs, query, kv), fa=attention.fa_plan(inputs), **ffn.tail_plan(inputs, pack))
    if _active(inputs):
        plans["engram"] = engram.engram_plan(inputs["engram"], resident=inputs.get("graph_inputs", False))
    return plans


# ── Request Preparation ───────────────


def graph_fields(inputs):
    """Provide initialized rows and per-Core slice sizes for a graph-owned generation."""
    values = _request(inputs)
    pack = inputs["pack_cores"]
    fields = mla.graph_fields(values, _QUERY, _KV)
    fields.update(attention.graph_fields(values))
    fields.update(ffn.tail_graph_fields(values))
    if _active(values):
        fields.update(engram.graph_fields(values["engram"], resident=True))
    return fields, plan_fields(values, _QUERY, _KV, pack), _QUERY, _KV


def prepare(worker, inputs, *, built, device_ids=None, stage_placements=None):
    _require_available(worker)
    device = worker._config.get("device_id", 0)
    if worker.level != 2 or device_ids is not None and tuple(device_ids) != (device,):
        raise ValueError("SWA requires the executing L2 device")
    values = _request(inputs)
    placements = values["stage_placements"] = dict(stage_placements or {})
    active = _active(values)
    if placements and (placements != _remapped() or values["options"]["layer"] != 0):
        raise ValueError("unexpected SWA output deployment")
    if active != any(number == 104 for number, _ in built[1]):
        raise ValueError("Engram build and SWA request disagree")
    with SramBinding(worker) as batch:
        front = mla.bind_mla_fields(batch, values, _QUERY, _KV)
        pack = front["pack_cores"]
        if placements:
            pack = tuple(143 if core == 0 else core for core in pack)
        stages = dict(mla=front, fa=attention.bind_fa_fields(batch, values, swa=True))
        stages.update(ffn.prepare_tail(batch, values, pack))
        if active:
            stages["engram"] = engram.bind_engram_fields(batch, values["engram"])
        plans = plan_fields(values, _QUERY, _KV, pack)
        weights, model_layout = _allocate_columns(batch, plans, stages, 0)
        workspace, ws_layout = _allocate_columns(batch, plans, stages, 1)
        layout = dict(ModelWeights=model_layout, layer_workspace=ws_layout)
        args = _assemble(stages, weights, workspace)
        binding = Binding(worker, built, batch, stages, layout, args, placements, values["options"]["layer"])
        binding.roots = validate_fields(binding, args)
    return binding


# ── Execution ─────────────────────────


def compile_layer(binding):
    binary, children = binding.built
    directions = {TensorArgType.INPUT: D.IN, TensorArgType.INOUT: D.INOUT, TensorArgType.OUTPUT_EXISTING: D.OUT}
    return ChipCallable.build(
        platform="wsesim",
        signature=[directions[binding.args.tag(i)] for i in range(binding.args.tensor_count())],
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=children,
    )


def execute(binding, handle, config, *, compiled_for=None):
    _require_available(binding.worker)
    if compiled_for is not None and (
        binding.worker is not compiled_for.worker
        or binding.built is not compiled_for.built
        or binding.layout != compiled_for.layout
        or binding.placements != compiled_for.placements
        or binding.layer != compiled_for.layer
    ):
        raise ValueError("SWA rebind requires the same Worker, program and deployment")
    validate_fields(binding, binding.args)
    run = binding.batch.launch(handle, binding.args, config)
    try:
        binding.batch.wait(run, timeout=1200)
    except TimeoutError:
        if run.finalized:
            raise
        binding.batch.wait(run, timeout=1200)
    binding.runs.append(run)
    binding.outputs = _outputs(binding)
    return run


def deploy(worker, inputs, *, built, device_ids=None, config=None, stage_placements=None):
    _require_available(worker)
    binding = prepare(worker, inputs, built=built, device_ids=device_ids, stage_placements=stage_placements)
    handle = None
    try:
        handle = worker.register(compile_layer(binding))
        execute(binding, handle, config or CallConfig())
        _retire(worker, handle)
        return binding
    except BaseException:
        release(binding, handle, failed=True)
        raise


def release(binding, handle, *, failed=False):
    """Reclaim SRAM before unregistering. Preserve an active failure if cleanup also fails."""
    worker = binding.worker
    if reclamation_pending(worker):
        return
    try:
        binding.batch.close()
    except BaseException:
        worker._dsv41_pending = (binding, handle)
        if not failed:
            raise
        return
    # A lost unregister acknowledgement leaves ownership uncertain until teardown.
    if handle is not None and not quarantined(worker):
        _retire(worker, handle, failed=failed)


def _retire(worker, handle, *, failed=False):
    try:
        worker.unregister(handle)
    except BaseException as error:
        lost = getattr(worker, "_dsv41_lost_registration", [])
        lost.append((handle, type(error).__name__, str(error)))
        worker._dsv41_lost_registration = lost
        if not failed:
            raise


# ── Results ───────────────────────────


def _outputs(binding):
    stages = binding.stages
    result = ffn.expert_outputs(stages["experts"])
    result["window"] = tuple(sorted(stages["mla"]["window"], key=lambda ep: ep.core))
    if "engram" in stages:
        result["engram_y"] = tuple(ep.slice(0, 4096) for ep in stages["mla"]["hc_work"])
    elif binding.layer == 1:
        # Fully masked rows preserve the original input without a lookup task.
        result["engram_y"] = stages["mla"]["roots"]["first.x"]
    return result


# ── Private Implementation ────────────


def _remapped():
    placements = {"wo_input": (143, *_CORES[1:])}
    for name, count in (("wo_projection", 4), ("hc_ffn", 8), ("gate", 2), ("ffn", 3)):
        placements[name] = (*_CORES[1:count], 0, *_CORES[count:])
    return placements


def _active(values):
    return values["options"]["layer"] == 1 and engram.active(values["engram"])


def _request(inputs):
    values = dict(inputs if isinstance(inputs, dict) else vars(inputs))
    if values["options"]["layer"] not in (0, 1):
        raise ValueError("SWA requires L0 or L1")
    visible, sink = values["sliding"]
    values["attention"] = dict(visible=visible, sink=sink)
    return values


def _segments(plans, core, kind):
    offset = 0
    for name, plan in plans.items():
        value = plan[kind].get(core)
        if value is None:
            continue
        if kind == 0:
            if not isinstance(value, bytes):
                raise TypeError(f"{name}: expected encoded model bytes")
            size = len(value)
        else:
            size = value
        if type(size) is not int or size < 0:
            raise ValueError(f"{name}: invalid size on Core {core}")
        if size:
            offset = (offset + 127) & ~127
            yield name, offset, size
            offset += size


def _allocate_columns(batch, plans, stages, kind):
    """Reserve one continuous column per Core before registering any stage writes."""
    layout = {}
    cores = (*_CORES, 143) if kind and 143 in plans["wo"][1] else _CORES
    for name, plan in plans.items():
        if set(plan[kind]).difference(cores):
            raise ValueError(f"{name}: unbound Core in SWA layout")
    for core in cores:
        segments = tuple(_segments(plans, core, kind))
        if not segments:
            raise ValueError(f"missing SWA storage on Core {core}")
        layout[core] = segments
    lengths = tuple(row[-1][1] + row[-1][2] for row in layout.values())
    memory = batch.worker.device_memory()
    addresses = {}
    for size in dict.fromkeys(lengths):
        owners = tuple(c for c, n in zip(cores, lengths, strict=True) if n == size)
        allocated = memory.alloc_local(owners, shape=(size,), dtype=DataType.UINT8)
        batch.callback(memory.free_local, allocated)
        addresses.update(zip(owners, allocated, strict=True))
    tensors = []
    for core, size in zip(cores, lengths, strict=True):
        address = addresses[core]
        tensor = address.tensor((size,), DataType.UINT8)
        register = batch.input if kind == 0 else batch.workspace
        payload = bytearray(size)
        for name, offset, count in layout[core]:
            data = plans[name][0][core] if kind == 0 else stages[name].get("init", {}).get(core)
            if data is not None:
                if len(data) != count:
                    raise ValueError(f"{name}: initializer extent differs on Core {core}")
                payload[offset : offset + count] = data
        register(tensor, child=0, core=core, address=address, data=bytes(payload))
        tensors.append(tensor)
    return tuple(tensors), MappingProxyType(layout)


def _assemble(stages, weights, workspace):
    front = stages["mla"]["args"]
    args = TaskArgs()

    def append(part, start=0, end=None):
        if part.scalar_count():
            raise ValueError("SWA accepts only tensor columns")
        for j in range(start, part.tensor_count() if end is None else end):
            args.add_tensor(part.tensor(j), part.tag(j))

    append(front, 0, 80)
    for tensor in workspace[:120]:
        args.add_tensor(tensor, TensorArgType.INOUT)
    append(front, 80, 680)
    append(stages["wo"]["args"])
    append(front, 680)
    for tensor in weights:
        args.add_tensor(tensor, TensorArgType.INPUT)
    append(stages["experts"]["args"])
    append(stages["fa"]["args"])
    if "engram" in stages:
        append(stages["engram"]["args"])
    if len(workspace) == 121:
        args.add_tensor(workspace[-1], TensorArgType.INOUT)
    return args


def _entry_columns(query, kv, placements):
    """Order the public roots independently of the Blocks that consume them."""
    i, m, o = TensorArgType.INPUT, TensorArgType.INOUT, TensorArgType.OUTPUT_EXISTING
    u8, u32, f32, bf = DataType.UINT8, DataType.UINT32, DataType.FLOAT32, DataType.BFLOAT16
    queries = tuple(sorted(36 * r + c for r, row in enumerate(query) for c in row))
    shards = tuple(sorted(36 * r + c for r, row in enumerate(kv) for c in row[:8]))
    hidden = tuple(36 * (k % 4) + 20 + k // 4 for k in range(40))
    yield "Window", m, u8, (256, 544), _WINDOW
    yield "layer_workspace", m, u8, None, _CORES
    yield "compact", o, bf, (32, 512), _WINDOW
    yield "slot_storage", i, u32, (8,), _WINDOW
    yield "K221.gather_mask", m, u32, (1,), tuple(c for c in _CORES if c not in _WINDOW)
    yield "HCQA.work", m, u8, (215040,), _DENSE
    yield "QANorm.packet", o, u8, (132,), _DENSE
    yield "QKV.query", o, bf, (8, 512), queries
    yield "QKV.kv", m, u8, (70720,), hidden
    yield "Window.shard", o, u8, (136,), shards
    yield "MLA.hidden", o, u8, (2048,), hidden
    yield "MLA.qr", o, u8, (10560,), queries

    def remap(name, cores):
        if not placements:
            return cores
        return tuple(placements[name][30 * (c // 36) + c % 36] for c in cores)

    yield "WO.pack", o, u8, (41984,), tuple(sorted(remap("wo_input", queries)))
    if placements:
        yield "WO.local.remote", m, u8, (347136,), (0,)
    yield "WO.local", m, u8, (313344,), queries[1:] if placements else queries
    yield "WO.reduce", m, u8, (149504,), tuple(sorted(set(_DENSE) - set(queries)))
    # Remapped K101 has a send-only block at Core 143 and one shared slot type.
    if placements:
        yield "WO.attention", o, u8, (1024,), remap("wo_projection", _DENSE)
    else:
        yield "WO.attention", o, bf, (8, 64), _DENSE
    yield "HCFFN.post_z", o, bf, (8, 4, 64), remap("hc_ffn", _DENSE)
    yield "HCFFN.xffn", o, u8, (1024,), remap("hc_ffn", _DENSE)
    yield "HCFFN.ffn_coeff", o, f32, (8, 24), remap("hc_ffn", _DENSE)
    yield "first.x", i, bf, (8, 4, 64), _DENSE
    yield "first.pre_mix", i, f32, (8, 4), _DENSE
    rotation = tuple(sorted((*queries, *shards)))
    if placements:
        yield "rotation", i, u8, (2048,), rotation
    else:
        yield "rotation", i, f32, (8, 32, 2), rotation
    yield "ModelWeights", i, u8, None, _CORES
    experts = ffn.expert_owners(placement=placements.get("gate"))
    for slot, rows in enumerate((2, 2, 1)):
        core = (experts[slot * 30],)
        yield f"Gate.requests[{slot}]", i, u8, (rows, 8), core
        if slot < 2:
            yield f"Gate.external_q[{slot}]", i, u8, (slot + 1, 5120), core
            yield f"Gate.external_s[{slot}]", i, u8, (slot + 1, 160), core
    yield "Gate.selection", o, u8, (48,), remap("hc_ffn", _DENSE[:8])
    yield "Gate.pair", o, u8, (128,), experts[:90:30]
    yield "Gate.dispatch.routed", o, u8, (84616,), tuple(experts[r] for group in ffn.EXPERT_UP[:3] for r in group)
    yield "Gate.dispatch.shared", m, u8, (84616,), tuple(experts[r] for r in ffn.EXPERT_UP[3])
    experts = ffn.expert_owners(placement=placements.get("ffn"))
    yield "FFN.output.routed", o, u8, (163840,), experts[:90:30]
    yield "FFN.output.shared", m, u8, (163840,), (experts[90],)
    yield "fa_result", o, u8, (32768,), _FA[::5]
    yield "fa_meta", i, DataType.UINT64, (8,), _FA
    yield "fa_mask", i, f32, (128,), _FA
    for b, core in enumerate(_FA):
        yield f"swa_pos[{b}]", i, DataType.INT32, (26 if b % 5 < 3 else 25,), (core,)


def _engram_columns():
    yield "Engram.image_mask", TensorArgType.INPUT, DataType.UINT8, (8,), _DENSE
    for name, size in zip(
        ("windows", "multipliers", "buckets", "offsets", "count", "table_ids"), (32, 32, 96, 96, 4, 192), strict=True
    ):
        yield "Engram." + name, TensorArgType.INPUT, DataType.UINT8, (size,), _DENSE[:4]


def validate_fields(binding, args):
    active = "engram" in binding.stages
    if args.scalar_count() or args.tensor_count() != 2026 + 104 * active + bool(binding.placements):
        raise ValueError("unexpected SWA entry signature")
    columns = list(_entry_columns(_QUERY, _KV, binding.placements))
    if active:
        columns.extend(_engram_columns())
    if binding.placements:
        columns.append(("WO.extra_workspace", TensorArgType.INOUT, DataType.UINT8, (65536,), (143,)))
    memory = binding.worker.device_memory()
    roots = {}
    position = 0
    seen = set()
    for name, tag, dtype, shape, cores in columns:
        values = []
        for core in cores:
            tensor = args.tensor(position)
            actual = tuple(tensor.shapes)
            expected = shape
            if expected is None:
                segments = binding.layout[name][core]
                expected = (segments[-1][1] + segments[-1][2],)
            if (
                args.tag(position) != tag
                or DataType(tensor.dtype) != dtype
                or actual != expected
                or tuple(tensor.strides) != tuple(prod(actual[k + 1 :]) for k in range(len(actual)))
            ):
                raise ValueError(
                    f"SWA root {position} {name} on Core {core} differs: {actual} {tensor.strides} "
                    f"{tensor.dtype} {args.tag(position)} expected {expected} {dtype.name} {tag}"
                )
            window = memory.get_base_addr(coreid=core)
            address = int.from_bytes(tensor.buffer.body, "little") + tensor.byte_offset
            nbytes = prod(actual) * get_element_size(dtype)
            if not window.base <= address < address + nbytes <= window.base + window.nbytes:
                raise ValueError(f"{position} {name} outside Core {core}")
            if tensor.buffer.identity in seen or tensor.buffer.identity == window.identity:
                raise ValueError(f"{position} {name} requires independent SRAM")
            seen.add(tensor.buffer.identity)
            memory.bind_input(tensor, shape=actual, dtype=dtype)
            if binding.roots and tensor != binding.roots[name][len(values)]:
                raise ValueError(f"{position} {name} differs from this SWA generation")
            values.append(tensor)
            position += 1
        roots[name] = tuple(values)
    if position != args.tensor_count():
        raise ValueError("unused SWA fields")
    return MappingProxyType(roots)
