# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bounded segment views for one ordered, same-Device SRAM exchange."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from struct import pack

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CoreCallable, DataType, TaskArgs, TensorArgType, get_element_size

from simpler_setup.kernel_compiler import KernelCompiler

from .tensor_transfer import Endpoint, _check_destinations, reject_source_destination_overlaps

DEVICE_CORES = 120
WORKSPACE_BYTES = 32768

# ── Program Build ─────────────────────


def build_core(platform="wsesim", *, build_dir, pto_isa_root=None, slots=12):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    return CoreCallable.build(
        signature=[D.IN] + [D.INOUT] * (slots - 1),
        binary=compiler.compile_incore(
            str(Path(__file__).with_suffix(".cpp")),
            core_type="",
            build_dir=str(build_dir),
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


# ── Resource Planning ─────────────────


def operand(batch, endpoint, dtype=DataType.UINT8):
    unit = get_element_size(dtype)
    if endpoint.nbytes % unit or endpoint.address.base % unit:
        raise ValueError("Indexer endpoint does not contain whole elements")
    tensor = endpoint.tensor(shapes=(endpoint.nbytes // unit,), dtype=dtype)
    view = batch.view(tensor, address=endpoint.address, child=endpoint.child, core=endpoint.core)
    if view.device != endpoint.device_id:
        raise ValueError("Indexer endpoint Device differs from the selected Device")
    return view


@dataclass(frozen=True)
class Exchange:
    rows: tuple
    kernel: int
    group: int
    transfers: tuple
    targets: tuple
    arguments: tuple

    @property
    def members(self):
        return sum(map(len, self.rows))


# ── Request Preparation ───────────────


def prepare(
    batch, moves, *, device_ids, kernel, group, members=None, sources=None, destinations=None, dtype=DataType.UINT8
):
    """Bind exact moves. Supplied root columns belong to the caller and keep their original order."""
    devices = tuple(device_ids)
    if len(devices) != 1:
        raise ValueError("Indexer exchange requires one Device")
    transfers = tuple(tuple(record) for record in moves)
    if not transfers:
        return None
    if type(kernel) is not int or not 0 <= kernel <= 0x7FFFFFFF or type(group) is not int or not 0 <= group < 8:
        raise ValueError("invalid Indexer exchange kernel or Group")
    cores, receivers, targets = _layout(transfers, devices[0], members)
    _check_destinations(targets)
    fields = len(transfers[0])
    active = tuple(core for core in cores if (0, core) in receivers)

    # Authorize only the union of live spans. Repeated source reads share one input.
    inputs, reads = _column((record[0] for record in transfers), sources, devices[0])
    outputs, writes = _column(targets, destinations, devices[0])
    task = TaskArgs()
    memory = batch.worker.device_memory()
    frames = memory.alloc_local(cores, shape=(WORKSPACE_BYTES,), dtype=DataType.UINT8)
    batch.callback(memory.free_local, frames)
    for core, addr in zip(cores, frames, strict=True):
        workspace = operand(batch, Endpoint(addr, WORKSPACE_BYTES, 0, core, devices[0]))
        batch.workspace(workspace, data=0)
        task.add_tensor(workspace.tensor, TensorArgType.INOUT)
    if sources is None:
        for source in inputs:
            task.add_tensor(operand(batch, source, dtype).tensor, TensorArgType.INPUT)
    if destinations is None:
        for dst in outputs:
            view = operand(batch, dst, dtype)
            batch.workspace(view)
            task.add_tensor(view.tensor, TensorArgType.INOUT)

    # Each row describes byte slices within the explicit roots, in receiver order.
    width = 1 + 2 * fields
    for core in active:
        rows = receivers[0, core]
        shape = (len(rows), width)
        allocation = memory.alloc_local((core,), shape=shape, dtype=DataType.UINT32)
        batch.callback(memory.free_local, allocation)
        (addr,) = allocation
        indices = addr.tensor(shapes=shape, dtype=DataType.UINT32)
        data = bytearray()
        for src, *dst in rows:
            line = [src.nbytes, *reads[_key(src)]]
            for ep in dst:
                line.extend(writes[_key(ep)])
            data.extend(pack(f"<{width}I", *line))
        batch.input(indices, address=addr, child=0, core=core, data=bytes(data))
        task.add_tensor(indices, TensorArgType.INPUT)

    for word in (kernel, group, fields, len(cores), len(inputs), len(outputs), len(active)):
        task.add_scalar(word)
    placement = bytes((*cores, *(e.core for e in inputs), *(e.core for e in outputs), *active))
    for offset in range(0, len(placement), 8):
        task.add_scalar(int.from_bytes(placement[offset : offset + 8], "little"))
    return Exchange((cores,), kernel, group, transfers, targets, (task,))


# ── Private Implementation ────────────


def _key(e):
    return e.core, e.address.identity, e.address.base, e.nbytes


def _column(endpoints, supplied, device):
    if supplied is None:
        return _ranges(endpoints)
    # Multiple views may share an allocation. Keep the caller's first covering slot.
    roots = tuple(supplied)
    by_allocation = defaultdict(list)
    for slot, root in enumerate(roots):
        if not isinstance(root, Endpoint) or root.child != 0 or root.device_id != device:
            raise ValueError("exchange root outside selected Device")
        by_allocation[root.core, root.address.identity].append((slot, root))
    positions = {}
    for ep in endpoints:
        key = _key(ep)
        if key in positions:
            continue
        for slot, root in by_allocation[ep.core, ep.address.identity]:
            offset = ep.address.base - root.address.base
            if 0 <= offset <= root.nbytes - ep.nbytes:
                positions[key] = slot, offset
                break
        else:
            raise ValueError("exchange segment outside supplied roots")
    return roots, positions


def _ranges(endpoints):
    by_allocation = defaultdict(list)
    for ep in endpoints:
        by_allocation[ep.core, ep.address.identity].append(ep)
    roots, positions = [], {}
    for spans in by_allocation.values():
        end = None
        for ep in sorted(spans, key=lambda e: e.address.base):
            start = ep.address.base
            if end is None or start > end:
                roots.append(ep)
                end = start + ep.nbytes
            elif start + ep.nbytes > end:
                end = start + ep.nbytes
                base = roots[-1].address
                roots[-1] = Endpoint(base, end - base.base, ep.child, ep.core, ep.device_id)
            positions[_key(ep)] = len(roots) - 1, start - roots[-1].address.base
    return tuple(roots), positions


def _layout(transfers, device, members):
    locations = set()
    receivers = defaultdict(list)
    sources, targets = [], []
    for record in transfers:
        if len(record) != len(transfers[0]) or len(record) not in (2, 3):
            raise ValueError("Indexer exchange requires uniform one- or two-destination records")
        if not all(isinstance(endpoint, Endpoint) for endpoint in record):
            raise ValueError("Indexer exchange requires bounded endpoints")
        src, dst = record[:2]
        place = dst.child, dst.core
        for i, ep in enumerate(record):
            if ep.child != 0 or ep.device_id != device or ep.nbytes != src.nbytes:
                raise ValueError("Indexer exchange requires equal bounded SRAM endpoints")
            if i and (ep.child, ep.core) != place:
                raise ValueError("Indexer multicast destinations must share the receiving Core")
            locations.add((ep.child, ep.core))
            (targets if i else sources).append(ep)
        receivers[place].append(record)
    reject_source_destination_overlaps(((e, 0, e.nbytes) for e in sources), ((e, 0, e.nbytes) for e in targets))
    active = locations if members is None else set(members)
    if members is not None and len(active) != len(members):
        raise ValueError("duplicate Indexer synchronization participant")
    if not locations <= active:
        raise ValueError("Indexer synchronization is missing a source or target")
    if any(child != 0 for child, _ in active):
        raise ValueError("Indexer synchronization must use the selected Device")
    cores = tuple(sorted(core for _, core in active))
    if any(type(core) is not int or not 0 <= core < DEVICE_CORES for core in cores):
        raise ValueError("Indexer exchange requires physical Core IDs within the Device")
    return cores, receivers, tuple(targets)
