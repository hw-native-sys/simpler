# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original deployment slicing with native physical bindings and explicit communication phases."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import CallConfig, DataType

from .....common import host_binding, tensor_transfer
from .....common.deployment import place_blocks, require_die
from .....common.exchange.native import upload
from .....common.host_binding import encode_bf16 as _bf
from .....common.host_binding import resident_dependencies
from .....common.operator_tasks import Pipeline
from .....common.peer_binding import prepare_peers as bind_peers
from . import layout as L

DEVICE_IDS = (0, 1, 2, 3)


@dataclass
class Deployment:
    worker: object
    addresses: tuple
    placement: tuple
    tables: tuple
    transport: tuple
    bindings: tuple
    outputs: dict
    inputs: tuple
    next_global_offset: int
    device_ids: tuple = DEVICE_IDS
    transfers: object = None
    input_dependencies: tuple = ()
    deferred_input: bool = False

    def register(self, worker, program):
        plan, kernels = self.native_tasks(program)
        return plan.register(self, worker, kernels)

    def native_tasks(self, program):
        plan = Pipeline(self.device_ids, program)
        plan.transfer(self.transfers)
        plan.retain.extend(self.bindings)
        phases = (34, 35, 135, 36)
        for phase in phases:
            if phase in (35, 135):
                plan.fence()
            for child, chip in enumerate(plan.chips):
                blocks = []
                for rank, (owner, core) in enumerate(self.placement):
                    if owner != child:
                        continue
                    arena = (self.addresses[rank] + L.ATTENTION).tensor(
                        shapes=(L.ARENA - L.ATTENTION,), dtype=DataType.UINT8
                    )
                    tensors = (
                        arena,
                        self.tables[rank],
                        self.transport[child],
                        *(source.tensor() for source in self.inputs[rank]),
                    )
                    blocks.append((core, tensors, (phase, rank, self.device_ids[child])))
                chip.add(phase, blocks, writes=(0, 2), groups=4)
        return plan, dict.fromkeys(phases, program.core)

    def output_bindings(self):
        return {
            name: [(self.addresses[rank] + offset, size) for rank, offset, size in records]
            for name, records in self.outputs.items()
        }

    def resident_outputs(self, completion):
        return {
            name: {
                "endpoints": tuple(
                    tensor_transfer.Endpoint(
                        self.addresses[rank] + offset,
                        size,
                        self.placement[rank][0],
                        self.placement[rank][1],
                        self.device_ids[self.placement[rank][0]],
                    )
                    for rank, offset, size in records
                ),
                "completion": completion,
            }
            for name, records in self.outputs.items()
        }

    def launch_into(self, orch, submission, config, dependencies=()):
        return submission.launch(self, orch, config, dependencies)

    def launch(self, submission, *, config=None):
        return self.worker.submit(
            lambda orch, _args, _config: self.launch_into(orch, submission, config or CallConfig())
        )


def prepare(
    worker,
    inputs,
    *,
    device_ids=DEVICE_IDS,
    placement=None,
    owners=None,
    arena_offset=0,
    global_offset=0,
    build_dir=None,
    pto_isa_root=None,
):
    dependencies = list(resident_dependencies(inputs))
    memories = require_die(worker, device_ids)
    owners = tuple(range(80)) if owners is None else tuple(owners)
    if len(owners) != 80 or len(set(owners)) != 80 or any(owner not in range(120) for owner in owners):
        raise ValueError("Expected 80 distinct physical owners within the 120-Core die")
    placement = place_blocks(((owner % 4, owner // 4) for owner in owners), placement)
    if any(sum(child == device for child, _ in placement) != 20 for device in range(4)):
        raise ValueError("HC FFN requires 20 owners on each Device")
    addresses = tuple(memories[child].get_base_addr(coreid=core) + arena_offset for child, core in placement)

    def endpoint(rank, offset, size):
        child, core = placement[rank]
        return tensor_transfer.Endpoint(addresses[rank] + offset, size, child, core, device_ids[child])

    if "native_root" in inputs:
        inputs = dict(inputs)
        root = Path(inputs["native_root"])
        inputs.update(
            fn=np.fromfile(root / "ffn-hc-950/fn.bin", "<f4").reshape(24, 4, 5120),
            scale=np.fromfile(root / "ffn-hc-950/scales.bin", "<f4"),
            bias=np.fromfile(root / "ffn-hc-950/base.bin", "<f4"),
            gamma=np.fromfile(root / "norm-a3-D105/gamma.bin", "<u2"),
        )
    direct = {"residual": [], "attention": [], "coeff": []}
    live, writes, uploads, edges = _prepare_inputs(inputs, endpoint, direct)
    for rank in range(80):
        for name, offset, size in [
            ("z", L.Z, 4096),
            ("work", L.WORK, 2048),
            ("statistics", L.STATISTICS, 1024),
            ("ffn_coeff", L.FFN_COEFF, 768),
            ("norm", L.NORM, 1024),
        ]:
            writes.append((f"{name}[{rank}]", endpoint(rank, offset, size)))
    host_binding.validate(memories, device_ids, live=live, writes=writes)
    for address, payload in uploads:
        upload(worker, address, payload)
    binding = bind_peers(
        worker,
        [endpoint(r, L.STATISTICS, 1024) for r in range(80)],
        memories,
        consumer_devices=device_ids,
        global_offset=global_offset,
        device_ids=device_ids,
    )
    bindings = [binding]
    cursor = binding.next_global_offset
    tables = [binding.endpoints[child] for child, core in placement]
    transport = binding.transport
    outputs = {
        "post_z": [(r, L.Z, 4096) for r in range(80)],
        "xffn": [(r, L.NORM, 1024) for r in range(80)],
        "ffn_coeff": [(r, L.FFN_COEFF, 768) for r in range(80)],
    }

    result = Deployment(
        worker,
        addresses,
        placement,
        tuple(tables),
        tuple(transport),
        tuple(bindings),
        outputs,
        tuple(zip(direct["residual"], direct["attention"], direct["coeff"])),
        cursor,
        tuple(device_ids),
        input_dependencies=tuple(dependencies),
    )
    if edges:
        result.transfers = tensor_transfer.prepare(worker, edges, memories, global_offset=cursor, device_ids=device_ids)
        result.next_global_offset = result.transfers.next_global_offset

    return result


def _prepare_inputs(inputs, endpoint, direct):
    live, writes, uploads, edges = [], [], [], []
    # Prepare all input bytes and bindings before writing to the SRAM arena.
    for name, offset, size, shape in (
        ("residual", L.RESIDUAL, 4096, (8, 4, 5120)),
        ("attention", L.ATTENTION, 1024, (8, 5120)),
        ("coeff", L.COEFF, 768, (8, 24)),
        ("fn", L.FN, 32768, (24, 4, 5120)),
        ("scale", L.SCALE, 12, (3,)),
        ("bias", L.BIAS, 96, (24,)),
        ("gamma", L.GAMMA, 10240, (5120,)),
    ):
        value = inputs[name]
        if isinstance(value, dict) and "endpoints" in value:
            value = value["endpoints"]
        is_resident = (
            isinstance(value, (tuple, list)) and bool(value) and isinstance(value[0], tensor_transfer.Endpoint)
        )
        if is_resident:
            if len(value) != 80:
                raise ValueError(f"{name}: resident owner count differs from the source deployment")
        else:
            value = np.asarray(value)
            if value.shape != shape:
                raise ValueError(f"{name}: expected shape {shape}, got {value.shape}")
        for rank in range(80):
            target = endpoint(rank, offset, size)
            if name in direct:
                direct[name].append(target)
            if is_resident:
                source = value[rank]
                if not isinstance(source, tensor_transfer.Endpoint) or source.nbytes != size:
                    raise ValueError(f"{name}: resident field extent differs from the source deployment")
                live.append((f"{name}[{rank}]", source))
                if name in direct and (source.child, source.core) == (target.child, target.core):
                    direct[name][rank] = source
                    continue
                if host_binding.same_span(source, target):
                    continue
                edges.append(tensor_transfer.Edge(source, target))
            else:
                payload = _encode_input_shard(name, value, rank)
                if len(payload) != size:
                    raise ValueError(f"{name}: encoded field extent differs from original deployment")
                uploads.append((target.address, payload))
            writes.append((f"{name}[{rank}]", target))
    return live, writes, uploads, edges


def _encode_input_shard(name, value, rank):
    start = 64 * rank
    if name in ("residual", "attention"):
        return _bf(value[..., start : start + 64])
    if name == "fn":
        bits = value[..., start : start + 64].astype("<f4").view("<u4")
        packed = (bits + np.uint32(0x1000)) & np.uint32(0xFFFFE000)
        rounded = np.where((bits & 0x7F800000) == 0x7F800000, bits, packed).view("<f4")
        full = np.zeros((4, 64, 32), "<f4")
        full[:, :, :24] = rounded.transpose(1, 2, 0)
        return full.tobytes()
    if name == "gamma":
        return _bf(value)
    return value.astype("<f4", copy=False).tobytes()
