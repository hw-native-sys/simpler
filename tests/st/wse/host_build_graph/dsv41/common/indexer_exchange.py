# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Local receiver tables for one ordered, same-domain SRAM exchange."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CoreCallable, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from . import fixed_global_regions as storage
from .deployment import allocate_frames
from .host_binding import physical_core_words
from .peer_binding import ENDPOINT_BYTES, prepare_sram_peers
from .tensor_transfer import Endpoint, reject_source_destination_overlaps
from .topology import DEVICE_CORES


def build_core(platform="wsesim", *, build_dir, pto_isa_root=None):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    return CoreCallable.build(
        signature=[D.INOUT, D.SCALAR, D.SCALAR],
        binary=compiler.compile_incore(
            str(Path(__file__).with_suffix(".cpp")),
            core_type="",
            build_dir=str(build_dir),
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def operand(batch, endpoint):
    view = batch.view(endpoint.tensor(), address=endpoint.address, child=endpoint.child, core=endpoint.core)
    if view.device != endpoint.device_id:
        raise ValueError("Indexer endpoint Device differs from the selected Device")
    return view


@dataclass(frozen=True)
class Exchange:
    rows: tuple
    kernel: int
    group: int
    transfers: tuple
    tables: tuple
    targets: tuple
    arguments: tuple

    @property
    def members(self):
        return sum(map(len, self.rows))


def _layout(transfers, device, members):
    locations = set()
    receivers = defaultdict(list)
    sources, targets = [], []
    for record in transfers:
        if len(record) != len(transfers[0]) or len(record) not in (2, 3):
            raise ValueError("Indexer exchange requires uniform one- or two-destination records")
        src, dst = record[:2]
        place = dst.child, dst.core
        for i, ep in enumerate(record):
            if not isinstance(ep, Endpoint) or ep.child != 0 or ep.device_id != device or ep.nbytes != src.nbytes:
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


def prepare(batch, moves, *, device_ids, kernel, group, members=None):
    """Each record has a source and one or two equally sized, exact receiver slices."""
    devices = tuple(device_ids)
    if len(devices) != 1:
        raise ValueError("Indexer exchange requires one Device")
    transfers = tuple(tuple(record) for record in moves)
    if not transfers:
        return None
    if type(kernel) is not int or not 0 <= kernel <= 0x7FFFFFFF or type(group) is not int or not 0 <= group < 8:
        raise ValueError("invalid Indexer exchange kernel or Group")
    cores, receivers, targets = _layout(transfers, devices[0], members)
    n = len(transfers[0])
    active = tuple(core for core in cores if (0, core) in receivers)
    sizes = tuple(ENDPOINT_BYTES * n * len(receivers[0, k]) for k in active)
    allocations, _ = allocate_frames(batch, active, sizes)
    writers = tuple(storage.region("exchange", dst.address, dst.nbytes) for dst in targets)
    storage.preflight(batch.worker, writers, disjoint=True)
    tables = []
    views = {}

    def view(ep):
        key = ep.address.identity, ep.address.base, ep.nbytes
        if key not in views:
            views[key] = operand(batch, ep)
        return views[key]

    for dst in targets:
        batch.workspace(view(dst))
    task = TaskArgs()
    # Fixed per-Core resource budget; C++ orchestration owns all plan layout and bounds checks.
    workspace_budget = 32768
    frames, _ = allocate_frames(batch, cores, (workspace_budget,) * len(cores))
    for core, addr in zip(cores, frames, strict=True):
        workspace = view(Endpoint(addr, workspace_budget, 0, core, devices[0]))
        batch.workspace(workspace, data=0)
        task.add_tensor(workspace.tensor, TensorArgType.INOUT)
    mask = 0
    for k, addr, size in zip(active, allocations, sizes, strict=True):
        mask |= 1 << cores.index(k)
        sources = [view(ep) for record in receivers[0, k] for ep in record]
        table = Endpoint(addr, size, 0, k, devices[0])
        tables.append(table)
        peers = prepare_sram_peers(batch, name="Indexer exchange", sources=sources, targets=[view(table)])
        task.add_tensor(peers.endpoints[0], TensorArgType.INPUT)
    receiver_words = tuple((mask >> bit) & ((1 << 64) - 1) for bit in range(0, DEVICE_CORES, 64))
    words = (kernel, group, n, len(cores), *receiver_words, *physical_core_words(cores))
    for word in words:
        task.add_scalar(word)
    return Exchange((cores,), kernel, group, transfers, tuple(tables), writers, (task,))
