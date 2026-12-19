# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build Engram with tagged DMA collectives."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import host_binding
from ...common.collective_build import compile_core
from ...common.deployment import place_blocks, require_die
from ...common.exchange.native import upload
from ...common.tensor_transfer import Endpoint
from ..engram.kernels.orchestration import layout as L
from ..engram.kernels.orchestration.deploy import (
    HASH_COLS,
    HIDDEN,
    INPUT_WIDTH,
    LOCAL_OUTPUT,
    LOOKUP_OWNERS,
    LOOKUP_TOKENS,
    MX_GROUP,
    ROW_WIDTH,
    SHARD,
    STREAMS,
    TOKENS,
    _placement,
    _prepare_weights,
    _producer_inputs,
    bind_residual,
    prepare_lookup,
)

HERE = Path(__file__).parent


@dataclass
class Deployment:
    worker: object
    arenas: tuple
    residual: tuple
    outputs: dict
    next_global_offset: int
    all_masked: bool
    write_lookup: bool
    dependencies: tuple
    upstream: object

    def _phase(self, orch, entry, config, phase, dependencies):
        # Encode logical placements separately from the physical device allocation.
        placements = bytes(a.core * 4 + a.child for a in self.arenas)
        devices = [next(a.device_id for a in self.arenas if a.child == i) for i in range(4)]
        arguments = []
        for child in range(4):
            args = TaskArgs()
            for rank, arena in enumerate(self.arenas):
                if arena.child == child:
                    args.add_tensor(arena.tensor(), TensorArgType.INOUT)
                    args.add_tensor(self.residual[rank].tensor(), TensorArgType.INPUT)
            args.add_scalar(phase)
            args.add_scalar(int(self.write_lookup))
            for device in devices:
                args.add_scalar(device)
            for i in range(0, len(placements), 4):
                args.add_scalar(int.from_bytes(placements[i : i + 4], "little"))
            for dependency in dependencies:
                args.add_dep(dependency)
            arguments.append(args)
        return orch.submit_next_level_group(entry, arguments, config, workers=list(range(4)))

    def launch(self, entry, *, config=None):
        if self.all_masked:
            return self.upstream
        config = config or CallConfig()

        def orchestration(orch, _args, _config):
            lookup = self._phase(orch, entry, config, 0, self.dependencies)
            partials = self._phase(orch, entry, config, 1, (lookup,))
            reduced = self._phase(orch, entry, config, 2, (partials,))
            self._phase(orch, entry, config, 3, (reduced,))

        return self.worker.submit(orchestration)

    def resident_output(self, completion):
        descriptor = dict(endpoints=self.outputs["y"], completion=completion)
        if self.all_masked and completion is None:
            descriptor["host_initialized"] = True
        return descriptor


def deploy(
    worker,
    inputs,
    *,
    owners=None,
    device_ids=(0, 1, 2, 3),
    placement=None,
    arena_offset=0,
    global_offset=0,
    live=(),
    lookup_outputs=False,
):
    dependencies = host_binding.resident_dependencies(_producer_inputs(inputs))
    memories = require_die(worker, device_ids)
    if arena_offset < 0 or arena_offset % 64:
        raise ValueError("Engram arena must be 64-byte aligned")
    placement = place_blocks(_placement(owners), placement)
    arenas = tuple(
        Endpoint(memories[child].get_base_addr(coreid=core) + arena_offset, L.ARENA, child, core, device_ids[child])
        for child, core in placement
    )
    mask = np.asarray(inputs["image_mask"])
    if mask.shape != (TOKENS,) or mask.dtype != np.bool_:
        raise ValueError("Expected boolean image mask [8]")
    all_masked = bool(mask.all())
    x, initial = bind_residual(arenas, inputs["x"])
    writes = [] if all_masked else [(f"Engram[{r}]", a) for r, a in enumerate(arenas)]
    sources = list(live)
    for r, endpoint in enumerate(x):
        (writes if initial else sources).append((f"x[{r}]", endpoint))
    host_binding.validate(memories, device_ids, live=sources, writes=writes)
    if all_masked:
        for r, payload in enumerate(initial):
            upload(worker, x[r].address, payload)
        upstream = None if initial else inputs["x"]["completion"]
        return Deployment(worker, arenas, x, {"y": x}, global_offset, True, False, dependencies, upstream)

    windows, multipliers, buckets, offsets, table_ids, slots = prepare_lookup(inputs)
    table_codes = np.asarray(inputs["table_codes"])
    table_scales = np.asarray(inputs["table_scales"])
    if table_codes.shape != (table_ids.size, ROW_WIDTH) or table_codes.dtype != np.uint8:
        raise ValueError(f"table_codes: expected uint8 [{table_ids.size},{ROW_WIDTH}]")
    if table_scales.shape != (table_ids.size, ROW_WIDTH // MX_GROUP) or table_scales.dtype != np.uint8:
        raise ValueError(f"table_scales: expected uint8 [{table_ids.size},{ROW_WIDTH // MX_GROUP}]")
    codes, scales, weight = _prepare_weights(inputs)

    for r, payload in enumerate(initial):
        upload(worker, x[r].address, payload)
    for rank, owner in enumerate(arenas[:LOOKUP_OWNERS]):
        token_slice = slice(rank * LOOKUP_TOKENS, (rank + 1) * LOOKUP_TOKENS)
        needed = np.unique(slots[token_slice])
        for offset, value in (
            (L.WINDOWS, windows[token_slice]),
            (L.MULTIPLIERS, multipliers.astype("<i8")),
            (L.BUCKETS, buckets),
            (L.OFFSETS, offsets),
            (L.COUNT, np.array([needed.size], dtype="<u4")),
            (L.TABLE_IDS, table_ids[needed]),
            (L.TABLE_CODES, table_codes[needed]),
            (L.TABLE_SCALES, table_scales[needed]),
        ):
            upload(worker, owner.address + offset, value.tobytes())

    outputs = {}
    if lookup_outputs:
        outputs["rows"] = (arenas[0].slice(L.ROWS, TOKENS * HASH_COLS * 4),)
        outputs["codes"] = (arenas[0].slice(L.CODES, TOKENS * INPUT_WIDTH),)
        outputs["scales"] = (arenas[0].slice(L.SCALES, TOKENS * INPUT_WIDTH // MX_GROUP),)
    columns = np.arange(STREAMS + 1)[:, None] * HIDDEN + np.arange(SHARD)
    for rank, owner in enumerate(arenas):
        last_axis = slice(rank * SHARD, (rank + 1) * SHARD)
        output_rows = (columns + rank * SHARD).reshape(-1)
        upload(worker, owner.address + L.WEIGHT, codes[output_rows].T.tobytes())
        upload(worker, owner.address + L.WEIGHT_SCALES, scales[output_rows].tobytes())
        upload(worker, owner.address + L.GATE_WEIGHT, weight[:, last_axis].tobytes())
        upload(worker, owner.address + L.IMAGE_MASK, mask.astype("u1").tobytes())
    if lookup_outputs:
        outputs["kv"] = tuple(a.slice(L.KV, TOKENS * LOCAL_OUTPUT * 2) for a in arenas)
    outputs["y"] = tuple(a.slice(L.Y, TOKENS * STREAMS * SHARD * 2) for a in arenas)
    return Deployment(worker, arenas, x, outputs, global_offset, False, lookup_outputs, dependencies, None)


def build(platform="wsesim", *, build_dir, pto_isa_root=None):
    compiler = KernelCompiler(platform)
    core = compile_core(
        compiler, HERE / "kernels/incore/kernel.cpp", [D.INOUT, D.IN] + [D.SCALAR] * 3, build_dir, pto_isa_root
    )
    return ChipCallable.build(
        signature=[D.INOUT, D.IN] * 20 + [D.SCALAR] * 26,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=compiler.compile_orchestration(
            "host_build_graph", str(HERE / "kernels/orchestration/orchestration.cpp"), build_dir=build_dir
        ),
        children=[(104, core)],
    )
