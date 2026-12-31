# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Public compilation, registration and resident deployment interface."""

from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ..wo_input import program as input_program
from ..wo_input.program import (
    allocate_frames,
    device_id,
    physical_core_id,
    physical_core_words,
    placement_override,
    preparation,
    region_owner,
)

OUT = 0
PARTIAL = 1024
SCRATCH = PARTIAL + 8 * 5120 * 4
ACTIVATION = 8 * (4096 + 128)
WORKSPACE_BYTES = 149504
WEIGHTS = (("wa", (4096, 128)), ("sa", (128, 128)), ("wb", (128, 5120)), ("sb", (5120, 4)))
WEIGHT_BYTES = sum(rows * cols for _, (rows, cols) in WEIGHTS)

_ORCHESTRATION = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"

# ── Program Build ─────────────────────


def build_fields(platform="wsesim", *, build_dir, pto_isa_root=None):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    return ChipCallable.build(
        platform=platform,
        signature=[D.INOUT] * 80 + [D.OUT] * 80 + [D.IN] * 192 + [D.SCALAR] * 22,
        func_name="field_entry",
        config_name="aicpu_orchestration_config",
        binary=KernelCompiler(platform).compile_orchestration(
            "host_build_graph", str(_ORCHESTRATION), build_dir=build_dir
        ),
        children=[(101, build_field_core(platform, build_dir=build_dir, pto_isa_root=pto_isa_root))],
    )


def build_field_core(platform="wsesim", *, build_dir=None, pto_isa_root=None, compensated_wo_a=False, compiled=None):
    """Build the standard or compensated WO variant; compensation applies to WO-A and WO-B."""
    compiler = KernelCompiler(platform)
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    core = CoreCallable.build(
        signature=[D.INOUT] + [D.IN] * 2 + [D.INOUT] * 5 + [D.SCALAR] * 8,
        binary=compiler.compile_incore(
            str(
                Path(__file__).parent
                / "kernels/incore"
                / ("t247_wo_projection_compensated.cpp" if compensated_wo_a else "t101_wo_projection.cpp")
            ),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    if compiled is not None:
        compiled[101, compensated_wo_a] = core
    return core


# ── Request Preparation ───────────────


def prepare_fields(worker, inputs, *, device_ids=None, pending=None, placement=None, batch=None, group_id=0):
    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("WO projection requires one group in 0..7")
    device = device_id(worker, device_ids)
    placement = placement_override(placement)
    cores = tuple(physical_core_id(region_owner(r % 4, r // 4), placement) for r in range(80))
    weights = encode_weights(inputs)
    with preparation(worker, batch, pending) as active:
        slots = tuple((0, c) for c in cores)
        pairs = ()
        # Same-batch views use graph dependencies. Completed sources stay protected until release.
        if pending is not None:
            sources = {
                name: dict(endpoints=values) for name, values in input_program.output_bindings(worker, pending).items()
            }
            if pending["batch"] is active:
                for value in sources.values():
                    value["operands"] = tuple(
                        active.view(ep.tensor(shapes=(8, ep.nbytes // 8)), address=ep.address, child=0, core=ep.core)
                        for ep in value["endpoints"]
                    )
            pairs = _resident(active, sources, (device,))
        # Only remote projection slots reserve landing space. Reduction-only slots own scratch.
        projections = _assign(slots, pairs)
        selected = [i for i, r in enumerate(projections) if r is not None]
        producers = tuple(cores[i] for i in selected)
        remote = {i for i in selected if pairs and pairs[projections[i]][0].core != cores[i]}
        sizes = [
            WORKSPACE_BYTES + (8 * 5120 * 4 if r is not None else 0) + (ACTIVATION if i in remote else 0)
            for i, r in enumerate(projections)
        ]
        arenas, partials = allocate_frames(active, cores, sizes)
        targets, cleanup = allocate_frames(active, cores, 1024)
        cleanup.callback(partials.pop_all().close)
        records, _ = allocate_frames(active, producers, WEIGHT_BYTES)
        args = TaskArgs()
        for core, address, size in zip(cores, arenas, sizes, strict=True):
            v = active.workspace(address.tensor((size,), DataType.UINT8), address=address, child=0, core=core, data=0)
            args.add_tensor(v.tensor, TensorArgType.INOUT)
        outputs = []
        for core, address in zip(cores, targets, strict=True):
            tensor = address.tensor((1024,), DataType.UINT8) if pairs else address.tensor((8, 64), DataType.BFLOAT16)
            view = active.output(tensor, child=0, core=core, address=address)
            outputs.append(view)
            args.add_tensor(view.tensor, TensorArgType.OUTPUT_EXISTING)
        if not pairs:
            activations = []
            for name, width in (("codes", 4096), ("scales", 128)):
                addresses, _ = allocate_frames(active, producers, 8 * width)
                data = np.asarray(inputs[name], dtype="u1").reshape(8, 8, width).transpose(1, 0, 2)
                activations.append((addresses, data, width))
        operands = [None] * 80
        ranks = []
        mask = 0
        for j, i in enumerate(selected):
            rank = projections[i]
            ranks.append(rank)
            mask |= 1 << i
            if pairs:
                operands[i] = tuple(v.tensor for v in pairs[rank])
                for v in pairs[rank]:
                    args.add_tensor(v.tensor, TensorArgType.INPUT)
            else:
                for addresses, data, width in activations:
                    addr = addresses[j]
                    v = active.input(
                        addr.tensor((8, width), DataType.UINT8),
                        child=0,
                        core=cores[i],
                        address=addr,
                        data=data[rank // 8].tobytes(),
                    )
                    args.add_tensor(v.tensor, TensorArgType.INPUT)
            addr = records[j]
            v = active.input(
                addr.tensor((WEIGHT_BYTES,), DataType.UINT8),
                child=0,
                core=cores[i],
                address=addr,
                data=weight_record(weights, rank),
            )
            args.add_tensor(v.tensor, TensorArgType.INPUT)
        for scalar in (
            group_id,
            int(bool(remote)),
            mask & ((1 << 64) - 1),
            mask >> 64,
            *physical_core_words(ranks),
            *physical_core_words(cores),
        ):
            args.add_scalar(scalar)
        return dict(
            worker=worker,
            batch=active,
            cleanup=cleanup,
            root_args=(args,),
            outputs=outputs,
            windows=arenas,
            projections=projections,
            device_ids=(device,),
            placement=slots,
            operands=operands,
            exchange=bool(remote),
        )


def encode_weights(inputs):
    raw = {name: np.asarray(inputs[name], dtype="u1") for name in ("wa", "sa", "wb", "sb")}
    return dict(
        wa=raw["wa"].reshape(64, 4, 4096, 32).transpose(0, 2, 1, 3),
        sa=raw["sa"].transpose(0, 2, 1, 3).reshape(64, 128, 128),
        wb=raw["wb"].transpose(1, 0, 2).reshape(64, 128, 5120),
        sb=raw["sb"].reshape(64, 2, 5120, 2).transpose(0, 2, 1, 3),
    )


def read_weights(root):
    root = Path(root)
    return dict(
        wa=np.memmap(root / "D99/w_nz.bin", mode="r", dtype="u1", shape=(8, 32, 4096, 32)),
        sa=np.memmap(root / "D99/w_scale.bin", mode="r", dtype="u1", shape=(8, 64, 1024, 2)),
        wb=np.memmap(root / "D102/w_nz.bin", mode="r", dtype="u1", shape=(160, 8192, 32)),
        sb=np.memmap(root / "D102/w_scale.bin", mode="r", dtype="u1", shape=(128, 5120, 2)),
    )


def weight_record(weights, rank):
    record = b"".join(weights[name][rank].tobytes() for name, _ in WEIGHTS)
    if len(record) != WEIGHT_BYTES:
        raise ValueError("WO weight record has the wrong extent")
    return record


# ── Execution ─────────────────────────


def launch(worker, handle, binding, config=None):
    """Return the pending Run. The caller waits before host reads or reuse of the batch."""
    if worker is not binding["batch"].worker:
        raise ValueError("SRAM binding belongs to another Worker")
    return binding["batch"].launch(handle, binding["root_args"][0], config)


# ── Results ───────────────────────────


def output_bindings(worker, binding):
    """Expose borrowed endpoints without waiting or transferring ownership."""
    if worker is not binding["worker"]:
        raise ValueError("WO outputs belong to a different Worker")
    return {
        "attention_out": tuple(Endpoint(v.address, v.nbytes, v.child, v.core, v.device) for v in binding["outputs"])
    }


def resident_outputs(binding, completion=None):
    return {
        name: dict(endpoints=values, operands=tuple(binding["outputs"]), completion=completion)
        for name, values in output_bindings(binding["worker"], binding).items()
    }


# ── Private Implementation ────────────


def _resident(batch, sources, devices):
    fields = []
    for name, width in (("codes", 4096), ("scales", 128)):
        endpoints = sources[name]["endpoints"]
        pending = sources[name].get("operands")
        if len(endpoints) != 64 or (pending is not None and len(pending) != 64):
            raise ValueError("WO requires all 64 replicated owners")
        views = []
        for endpoint in endpoints:
            if endpoint.device_id != devices[endpoint.child] or endpoint.nbytes != 8 * width:
                raise ValueError(f"invalid WO {name} endpoint")
            if pending is None:
                view = batch.input(endpoint.tensor(shapes=(8, width)), child=endpoint.child, core=endpoint.core)
            else:
                view = pending[len(views)]
                if (
                    view.tensor.buffer.identity != endpoint.address.identity
                    or view.base != endpoint.address.base
                    or view.nbytes != endpoint.nbytes
                    or (view.child, view.core) != (endpoint.child, endpoint.core)
                    or not view.contiguous
                    or tuple(view.tensor.shapes) != (8, width)
                    or view.tensor.dtype != DataType.UINT8.value
                ):
                    raise ValueError("WO pending source differs from endpoint")
                batch.indirect_input(view)
            views.append(view)
        fields.append(views)
    pairs = list(zip(*fields, strict=True))
    if any((a.child, a.core) != (b.child, b.core) for a, b in pairs):
        raise ValueError("WO codes and scales must have matching owners")
    return pairs


def _assign(slots, pairs):
    """Permute projections to match producer owners while keeping the reduction slots fixed."""
    if not pairs:
        return (*range(64), *([None] * 16))
    owners = {(a.child, a.core): r for r, (a, _) in enumerate(pairs)}
    if len(owners) != 64:
        raise ValueError("WO requires distinct producer owners")
    assigned = [None] * len(slots)
    vacant = []
    for segment in range(4):
        # Every region-local pair saves the same 33,792 bytes. All 20 reduction owners are eligible.
        local = range(segment, len(slots), 4)
        selected = sorted(local, key=lambda i: slots[i] not in owners)[:16]
        for slot in selected:
            if slots[slot] in owners:
                assigned[slot] = owners[slots[slot]]
            else:
                vacant.append(slot)
    for slot, rank in zip(vacant, sorted(set(range(64)) - set(assigned)), strict=True):
        assigned[slot] = rank
    return tuple(assigned)
