# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""The C1 cache, index and paged attention inside one layer initialization transaction."""

from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import fixed_global_regions as storage
from .....common.c1_cache import allocate_cache
from .....common.deployment import LI_GROUPS
from .....common.index_cache_binding import index_target_spans
from .....common.topology import physical_core_id
from .....operators.retrieval.kernels.orchestration import deploy as retrieval
from .....operators.retrieval.kernels.orchestration.layout import partition
from .... import index_project
from ....l0_swa.kernels.orchestration.deploy import index_projection
from ....l2_c2_full.kernels.orchestration import cache_producers
from ....l2_c2_full.kernels.orchestration.backbone import prepare_front, prepare_tail
from ....l2_c2_full.kernels.orchestration.deploy import _fixed_operands
from ....l3_c2_reuse.kernels.orchestration.deploy import prepare_attention
from ....sources import layer_sources
from ...index_inputs import validate_inputs

MIB = 1024 * 1024


@dataclass(frozen=True)
class Layout:
    start: int
    sites: tuple
    rows: tuple
    merges: tuple
    cache_sites: frozenset

    @property
    def slots(self):
        return self.sites


def positions(inputs):
    opts = inputs["options"]
    start = opts["index_start"]
    if opts["index_ratio"] != 1 or type(start) is not int or not 0 <= start <= 131072 - 8:
        raise ValueError("invalid C1 history position")
    sites = tuple(tuple((0, physical_core_id(owner)) for owner in group) for group in LI_GROUPS)
    rescan = layer_sources(opts["layer"])[0] == "c1_reindex"
    rows = tuple(tuple(f.rows for f in partition(start + t + 1, rescan=rescan)) for t in range(8))
    return Layout(start, sites, rows, tuple(group[0] for group in sites), frozenset((0, i) for i in range(8)))


class Caches:
    """Two complete initial releases followed by the ordered device writes."""

    def __init__(self, binding, inputs, pool_offset):
        self.worker = binding.worker
        self.frame_owner = None
        memories = (binding.bindings.memory,)
        self.stack = ExitStack()
        self.reader = ExitStack()
        self.stack.callback(self.reader.close)
        binding.calls.resources.callback(self.stack.close)
        main = [
            storage.global_region(
                "main cache", memories, binding.device_ids, pool_offset, np.asarray(inputs["attention"]["pool"]).nbytes
            )
        ]
        index = []
        self.fields = allocate_cache(self.worker, inputs, memories[0], main, index, self.reader, self.stack)
        storage.preflight(self.worker, (*main, *index), disjoint=True)
        self.main = storage.Reservation(self.worker, main, publications=2)
        self.reader.callback(self.main.close)
        self.index = storage.Reservation(self.worker, index, publications=2)
        self.stack.callback(self.index.close)

    def release(self):
        """Called after abort has settled both cache writers."""
        self.stack.close()

    def update_key(self, pages, start):
        targets = index_target_spans(self.worker, pages, start, 8)
        return self.index.writer(storage.region("K row", e.address, e.nbytes) for row in targets for e in row)


@dataclass(frozen=True)
class Indexed:
    index: object
    scan: object
    attention: object
    tasks: tuple
    destinations: ExitStack
    cache: object = None


def start_front(binding, inputs):
    layout = positions(inputs)
    retrieval.check_scan_groups(layout.sites, layer_barrier=True)
    front = prepare_front(binding, dict(inputs, compensated_wq_b=True), scan_plan=layout)
    return layout, front


def _scan(binding, inputs, front, layout, fields, sparse, *, cache=None):
    batch = binding.batch
    devices = binding.device_ids
    index = index_project.prepare(batch, inputs, front, scan_plan=layout, device_ids=devices)
    binding.stages.update(index_project=index.projection, scan_inputs=index.delivery)
    abi = binding.bindings
    for name, args in index.arguments.items():
        abi.add(name, args)
    values = dict(index.scan_inputs, start=layout.start, ratio=1, history=inputs["index"]["history"], **fields)
    destinations = ExitStack()
    # An explicit cross-batch export moves the callbacks before this batch retires.
    batch.callback(destinations.close)
    plan = retrieval.plan_scan(
        binding.worker,
        values,
        mode=retrieval.RetrievalMode.C1,
        device_ids=devices,
        destination_cleanup=destinations,
        projection=retrieval.Projection(batch, layout, index.scan_operands),
    )
    scan = retrieval.prepare(batch, plan, global_offset=binding.next_global_offset)
    binding.stages["retrieve" if cache is not None else "reindex"] = scan
    selection = scan.outputs["selection_fa"]
    sparse.update(selection_scan=scan, selection_fa=selection)
    fa = prepare_attention(binding, inputs, front, sparse)
    if cache is None:
        abi.bind_home(batch, fa["source"].homes, writer_children=())
    abi.bind_operands(batch, fa["fixed_operands"])
    abi.add("scan", scan.task_args)
    abi.add("attention", fa["tasks"])
    prepare_tail(binding, inputs, front, fa)
    index.validate()
    tasks = abi.seal(batch, dependencies=front["dependencies"])
    return Indexed(index, scan, fa, tasks, destinations, cache)


def prepare(binding, inputs, *, pool_offset):
    validate_inputs(inputs)
    sources = Caches(binding, inputs, pool_offset)
    layout, front = start_front(binding, inputs)
    cache = cache_producers.prepare(
        binding.batch,
        inputs,
        device_ids=binding.device_ids,
        front=front,
        projection=index_projection(inputs),
        sources=sources,
        pool_offset=pool_offset,
    )
    main, index = cache.main_cache, cache.index_cache
    binding.next_global_offset = max(binding.next_global_offset, (pool_offset + main["pool"]["nbytes"] + 63) // 64 * 64)
    binding.stages.update(main_cache=main, index_cache=index, compressor=cache.compressor, key=cache.key)
    abi = binding.bindings
    abi.bind_home(binding.batch, main["pool"]["home_tensors"], writer_children=(0,))
    abi.bind_operands(binding.batch, _fixed_operands(cache))
    for name, args in cache.arguments.items():
        abi.add(name, args)
    home = TaskArgs()
    home.add_tensor(main["pool"]["home_tensors"][0], TensorArgType.INOUT)
    abi.add("main_pool", (home,))
    fields = dict(main_cache=main, index_cache=index, publish_pages=True)
    sparse = dict(main_cache=main, table=main["table"])
    return _scan(binding, inputs, front, layout, fields, sparse, cache=cache)


def prepare_rescan(binding, inputs, fields, sparse):
    layout, front = start_front(binding, inputs)
    batch = binding.batch
    if "candidate_scan" in fields:
        operands = list(fields["index_cache"]["split_pages"]["pending"].values())
        for ep in fields["cand_pool"].values():
            tensor = ep.tensor(shapes=(1, 2049), dtype=DataType.INT32)
            operands.append(batch.view(tensor, child=ep.child, core=ep.core, address=ep.address))
        binding.bindings.bind_operands(batch, operands)
    elif "index_cache" in fields:
        operands = []
        for ep in fields["cand_pool"].values():
            operands.append(ep.protected_input(batch, shapes=(1, 2049), dtype=DataType.INT32))
        for ep in fields["index_cache"]["split_pages"]["endpoints"].values():
            operands.append(ep.protected_input(batch, shapes=(ep.nbytes // 4,), dtype=DataType.UINT32))
        binding.bindings.bind_operands(batch, operands)
    return _scan(binding, inputs, front, layout, fields, sparse)
