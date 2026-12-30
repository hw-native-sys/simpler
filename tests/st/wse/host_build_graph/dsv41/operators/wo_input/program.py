# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Public compilation, registration and resident deployment interface."""

from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import (
    ChipCallable,
    CoreCallable,
    DataType,
    TaskArgs,
    Tensor,
    TensorArgType,
)
from simpler.wse import SramOperand

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint

HEADS = 0
CODES = HEADS + 8192
SCALES = CODES + 32768
FRAME_BYTES = SCALES + 1024

# ── Program Build ─────────────────────


def build_fields(platform="wsesim", *, build_dir, pto_isa_root=None, attention_count=0):
    if attention_count not in (0, 1, 16):
        raise ValueError("WO input requires local heads, a complete source or 16 roots")
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    binary = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return ChipCallable.build(
        platform=platform,
        signature=[D.INOUT] * 128 + [D.IN] * (64 + attention_count) + [D.SCALAR] * 12,
        func_name="field_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=[(26, build_field_core(platform, build_dir=build_dir, pto_isa_root=pto_isa_root))],
    )


def build_field_core(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    """Compile the shared arithmetic with the complete-source entry ABI."""
    compiler = KernelCompiler(platform)
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    return CoreCallable.build(
        signature=[D.INOUT] * 2 + [D.IN] * 9 + [D.SCALAR] * 14,
        binary=compiler.compile_incore(
            str(Path(__file__).parent / "kernels/incore/t26_wo_input.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


# ── Request Preparation ───────────────


def prepare_fields(worker, inputs, *, device_ids=None, placement=None, batch=None, group_id=0):
    """Bind preloaded heads or resident attention roots and the rank-local rotation records."""
    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("WO input requires one group in 0..7")
    device = device_id(worker, device_ids)
    placement = placement_override(placement)
    cores = tuple(physical_core_id(region_owner(i // 16, i % 16), placement) for i in range(64))
    attention = _encode(inputs["attention"], "attention")
    rotation = _encode(inputs["rotation"], "rotation")
    with preparation(worker, batch) as active:
        resident = ()
        if isinstance(attention, tuple):
            if len(attention) not in (1, 16):
                raise ValueError("expected one complete FA result or sixteen head roots")
            resident = tuple(_resident(active, source, 524288 // len(attention)) for source in attention)
        # K26 fills the complete record on resident paths. Host cases preload the first eight rows.
        windows, cleanup = allocate_frames(active, cores, FRAME_BYTES)
        # A single external FA source lands on the first pack owner before row distribution.
        relay = len(resident) == 1 and resident[0].core not in cores
        sizes = (65536 + (524288 if relay else 0),) + (65536,) * 63
        workspace, _ = allocate_frames(active, cores, sizes)
        outputs = dict(codes=[None] * 64, scales=[None] * 64)
        rotations = []
        if isinstance(rotation, bytes):
            tables, _ = allocate_frames(active, cores, 2048)
        else:
            if not rotation:
                raise ValueError("expected at least one rotation record")
            replicas = tuple(_resident(active, source, 2048) for source in rotation)
            by_core = {}
            for view in replicas:
                existing = by_core.setdefault(view.core, view)
                if existing.base != view.base or existing.tensor.buffer != view.tensor.buffer:
                    raise ValueError("conflicting rotation replicas on one Core")
        mask = 0
        for i, core in enumerate(cores):
            rank = 32 * ((i % 16) // 8) + 8 * (i // 16) + i % 8
            owner = dict(child=0, core=core)
            addr = windows[i]
            frame = addr.tensor((FRAME_BYTES,), DataType.UINT8)
            if resident:
                active.output(frame, address=addr, **owner)
            else:
                data = encode_bf16(attention[:, rank]) + bytes(FRAME_BYTES - CODES)
                active.workspace(frame, address=addr, data=data, **owner)
            ws = workspace[i]
            active.workspace(ws.tensor((sizes[i],), DataType.UINT8), address=ws, data=0, **owner)
            if isinstance(rotation, bytes):
                table = tables[i]
                t = active.input(table.tensor((2048,), DataType.UINT8), address=table, data=rotation, **owner)
            else:
                t = by_core.get(core, replicas[rank % len(replicas)])
                if t.core != core:
                    mask |= 1 << i
            rotations.append(t)
            for name, offset, size in (("codes", CODES, 32768), ("scales", SCALES, 1024)):
                outputs[name][rank] = Endpoint(addr + offset, size, 0, core, device)
        return dict(
            worker=worker,
            batch=active,
            device_ids=(device,),
            cleanup=cleanup,
            windows=windows,
            cores=cores,
            outputs=outputs,
            placement=tuple((0, physical_core_id(i, placement)) for i in range(120)),
            workspace={
                (0, c): active.view(w.tensor((size,), DataType.UINT8), address=w, child=0, core=c)
                for c, w, size in zip(cores, workspace, sizes, strict=True)
            },
            rotation=rotations,
            remote=mask,
            attention=resident,
            frame_bytes=FRAME_BYTES,
            group_id=group_id,
        )


def arguments(binding, *, group_id, local_packets=False):
    args = TaskArgs()
    _fill_root(args, binding, group_id=group_id, local_packets=local_packets)
    return args


# ── Execution ─────────────────────────


def launch_device(worker, handle, binding, config=None):
    """Return the pending Run. The caller waits before host reads or reuse of the batch."""
    if worker is not binding["batch"].worker:
        raise ValueError("SRAM binding belongs to another Worker")
    root = TaskArgs()
    _fill_root(
        root,
        binding,
        group_id=binding["group_id"],
        local_packets=binding.get("local_packets", False),
    )
    return binding["batch"].launch(handle, root, config)


# ── Results ───────────────────────────


def output_bindings(worker, binding):
    """Expose borrowed endpoints without waiting or transferring ownership."""
    if worker is not binding["worker"]:
        raise ValueError("WO input belongs to another Worker")
    return binding["outputs"]


# ── Private Implementation ────────────


def _resident(batch, source, size):
    if isinstance(source, Endpoint):
        view = source.protected_input(batch)
    elif isinstance(source, SramOperand):
        batch.indirect_input(source)
        view = source
    else:
        raise ValueError("resident WO operands require a Core and allocation identity")
    if tuple(view.tensor.shapes) != (size,) or view.tensor.dtype != DataType.UINT8.value or not view.contiguous:
        raise ValueError(f"expected a contiguous WO byte record of length {size}")
    return view


def _encode(value, name):
    if isinstance(value, dict):
        value = value["endpoints"]
    if isinstance(value, (Tensor, SramOperand, Endpoint)):
        return (value,)
    if isinstance(value, (tuple, list)) and value and isinstance(value[0], (Tensor, SramOperand, Endpoint)):
        return tuple(value)
    data = value if isinstance(value, np.ndarray) else getattr(value, "data", value)
    if name == "attention":
        return np.asarray(data).reshape(8, 64, 512)
    return np.asarray(data, dtype="<f4").reshape(8, 32, 2).tobytes()


def _fill_root(args, binding, *, group_id, local_packets=False):
    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("WO input requires its actual 64-owner Group ID")
    if type(local_packets) is not bool or (local_packets and (len(binding["attention"]) != 16 or binding["remote"])):
        raise ValueError("local WO packet groups require synchronized attention roots and local rotation")
    for address in binding["windows"]:
        tag = TensorArgType.OUTPUT_EXISTING if binding["attention"] else TensorArgType.INOUT
        args.add_tensor(address.tensor((binding["frame_bytes"],), DataType.UINT8), tag)
    for core in binding["cores"]:
        args.add_tensor(binding["workspace"][0, core].tensor, TensorArgType.INOUT)
    for source in binding["rotation"]:
        args.add_tensor(source.tensor, TensorArgType.INPUT)
    for source in binding["attention"]:
        args.add_tensor(source.tensor, TensorArgType.INPUT)
    args.add_scalar(group_id)
    args.add_scalar(len(binding["attention"]))
    args.add_scalar(int(local_packets))
    args.add_scalar(int(binding["remote"]))
    for word in physical_core_words(binding["cores"]):
        args.add_scalar(word)


def placement_override(core_ids):
    """Validate optional physical Core IDs in logical owner order."""
    if core_ids is None:
        return None
    cores = tuple(core_ids)
    if (
        len(cores) != 120
        or any(type(core) is not int or not 0 <= core < 120 for core in cores)
        or len(set(cores)) != 120
    ):
        raise ValueError(f"placement requires {120} distinct physical Core IDs in [0, {120 - 1}]")
    return cores


def region_owner(region, local):
    """Map a reticle-local logical coordinate to its [0, 119] logical owner."""
    return 30 * region + local


def interleaved_owner(rank):
    """Map a reticle-interleaved logical rank to its [0, 119] logical owner."""
    return region_owner(rank % 4, rank // 4)


def physical_core_id(owner, core_ids=None):
    if type(owner) is not int or not 0 <= owner < 120:
        raise ValueError(f"logical owner outside [0, {120 - 1}]")
    if core_ids is not None:
        return core_ids[owner]
    region, local = divmod(owner, 30)
    return 30 * region + local


def cores_for(count, placement):
    mapping = placement_override(placement)
    return tuple(physical_core_id(interleaved_owner(rank), mapping) for rank in range(count))


def device_id(worker, selected=None):
    """Validate the single Device selected by the L2 Worker."""
    if worker.level != 2:
        raise ValueError("DSv4.1 deployment requires an L2 Worker")
    if isinstance(selected, (tuple, list)):
        if len(selected) != 1:
            raise ValueError("DSv4.1 accepts exactly one Device")
        selected = selected[0]
    actual = worker._config.get("device_id", 0)
    if selected is not None and int(selected) != actual:
        raise ValueError("DSv4.1 placement must use the L2 Worker's executing Device")
    return actual


def physical_core_words(cores, *, capacity=None, distinct=True):
    """Pack eight physical Core IDs into each scalar for direct Chip calls."""
    values = tuple(cores)
    if capacity is not None and len(values) > capacity:
        raise ValueError("physical Core list exceeds its logical capacity")
    if any(type(core) is not int or not 0 <= core < 120 for core in values):
        raise ValueError(f"physical Core IDs must be distinct values in [0, {120 - 1}]")
    if distinct and len(set(values)) != len(values):
        raise ValueError("physical Core IDs must be distinct")
    if capacity is None:
        capacity = len(values)
    data = bytes(values) + bytes(capacity - len(values))
    return tuple(int.from_bytes(data[start : start + 8], "little") for start in range(0, capacity, 8))


def bf16_bytes(values):
    """Pack logical floats as little-endian, nearest-even BF16, preserving Inf/NaN."""
    bits = np.asarray(values, dtype="<f4").view("<u4")
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
    special = (bits & 0x7F800000) == 0x7F800000
    return np.where(special, bits >> 16, rounded).astype("<u2").tobytes()


def encode_bf16(values):
    values = np.asarray(values)
    if values.dtype.kind == "u" and values.dtype.itemsize == 2:
        return values.astype("<u2", copy=False).tobytes()
    return bf16_bytes(values)


@contextmanager
def preparation(worker, batch=None, *sources):
    """Join the caller's batch or adopt the frames of completed upstream calls."""
    from simpler.wse import SramBinding  # noqa: PLC0415

    sources = [source for source in sources if source is not None]
    if batch is not None:
        if batch.worker is not worker or any(source["batch"] is not batch for source in sources):
            raise ValueError("pending operands require their producing batch")
        yield batch
        return
    if any(source["batch"].worker is not worker for source in sources):
        raise ValueError("resident operands belong to another Worker")
    retained = []
    try:
        for source in sources:
            cleanup = source["cleanup"]
            retained.append((cleanup, cleanup.pop_all()))
        with SramBinding(worker) as active:
            for cleanup, frames in retained:
                cleanup.callback(frames.close)
                active.callback(cleanup.close)
            retained.clear()
            yield active
    finally:
        # A rejected acquisition leaves the previous, possibly running, owner intact.
        for cleanup, frames in retained:
            cleanup.callback(frames.close)


def allocate_frames(batch, cores, sizes):
    """Allocate per-role frames on the single L2 Device and register rollback immediately."""
    from simpler.task_interface import DataType  # noqa: PLC0415

    memory = batch.worker.device_memory()
    cores = tuple(cores)
    counts = (sizes,) * len(cores) if isinstance(sizes, int) else tuple(sizes)
    if len(set(cores)) != len(cores) or len(counts) != len(cores):
        raise ValueError("expected one frame size per distinct physical Core")
    cleanup = ExitStack()
    batch.callback(cleanup.close)
    grouped = {}
    for core, count in zip(cores, counts, strict=True):
        if type(count) is not int or count <= 0:
            raise ValueError("frame size must be positive")
        grouped.setdefault(count, []).append(core)
    by_core = {}
    for count, owners in grouped.items():
        addresses = memory.alloc_local(tuple(owners), shape=(count,), dtype=DataType.UINT8)
        cleanup.callback(memory.free_local, addresses)
        by_core.update(zip(owners, addresses, strict=True))
    return tuple(by_core[core] for core in cores), cleanup
