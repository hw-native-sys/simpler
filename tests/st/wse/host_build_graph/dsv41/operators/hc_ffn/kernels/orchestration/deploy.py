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
from simpler.task_interface import CallConfig, TaskArgs, TensorArgType

from .....common import host_binding, tensor_transfer
from .....common.deployment import require_die
from .....common.exchange.native import upload
from .....common.host_binding import encode_bf16 as _bf
from .....common.host_binding import resident_dependencies
from .....common.peer_binding import prepare_peers as bind_peers
from . import layout as L

DEVICE_IDS = (0, 1, 2, 3)


def _bytes(value, dtype=None):
    value = getattr(value, "data", value) if not isinstance(value, np.ndarray) else value
    return np.asarray(value, dtype=dtype).tobytes()


@dataclass
class Deployment:
    worker: object
    addresses: tuple
    placement: tuple
    tables: tuple
    transport: tuple
    bindings: tuple
    outputs: dict
    next_global_offset: int
    device_ids: tuple = DEVICE_IDS
    transfers: object = None
    transfer_program: object = None
    dependencies: tuple = ()
    gather: object = None
    gather_program: object = None

    def _phase(self, orch, entry, config, phase, dependencies=()):
        arguments = []
        for child in range(4):
            args = TaskArgs()
            ranks = [rank for rank, place in enumerate(self.placement[:80]) if place[0] == child]
            for rank in ranks:
                args.add_tensor(
                    tensor_transfer.Endpoint(
                        self.addresses[rank],
                        L.ARENA,
                        child,
                        self.placement[rank][1],
                        self.device_ids[child],
                    ).tensor(),
                    TensorArgType.INOUT,
                )
                args.add_tensor(self.tables[rank], TensorArgType.INPUT)
            args.add_tensor(self.transport[child], TensorArgType.INOUT)
            args.add_scalar(phase)
            args.add_scalar(child)
            for dep in dependencies:
                args.add_dep(dep)
            arguments.append(args)
        return orch.submit_next_level_group(entry, arguments, config, workers=list(range(4)))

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

    def launch(self, entry, *, config=None):
        config = config or CallConfig()
        handles = self.transfer_program.register(self.worker, self.transfers.counts) if self.transfers else None
        gather_handles = self.gather_program.register(self.worker, self.gather.counts) if self.gather else None

        def orchestration(orch, _args, _config):
            previous = self.dependencies
            if self.transfers:
                previous = self.transfers.launch(orch, handles, config, dependencies=previous)
            if self.gather:
                previous = self.gather.launch(orch, gather_handles, config, dependencies=previous)
            previous = (self._phase(orch, entry, config, 34, previous),)
            previous = (self._phase(orch, entry, config, 35, previous),)
            previous = (self._phase(orch, entry, config, 135, previous),)
            previous = (self._phase(orch, entry, config, 36, previous),)

        return self.worker.submit(orchestration)


def prepare(  # noqa: PLR0912
    worker,
    inputs,
    *,
    device_ids=DEVICE_IDS,
    arena_offset=0,
    global_offset=0,
    build_dir=None,
    pto_isa_root=None,
):  # noqa: PLR0912
    dependencies = list(resident_dependencies(inputs))
    memories = require_die(worker, device_ids)
    placement = tuple((r % 4, r // 4) for r in range(80))
    addresses = tuple(memories[child].get_base_addr(coreid=core) + arena_offset for child, core in placement)
    edges = []

    def endpoint(rank, offset, size):
        child, core = placement[rank]
        return tensor_transfer.Endpoint(addresses[rank] + offset, size, child, core, device_ids[child])

    def put(rank, offset, value, size=None):
        if isinstance(value, tensor_transfer.Endpoint):
            if size is not None and size != value.nbytes:
                raise ValueError("source resident extent differs from declared field")
            target = endpoint(rank, offset, value.nbytes)
            if value.address.base != target.address.base or value.device_id != target.device_id:
                edges.append(tensor_transfer.Edge(value, target))
        else:
            if size is not None and len(value) != size:
                raise ValueError("encoded field extent differs from original deployment")
            upload(worker, addresses[rank] + offset, value)

    def resident(name):
        value = inputs[name]
        if isinstance(value, dict) and "endpoints" in value:
            return value["endpoints"]
        return value

    aliases = {
        "x": "residual",
        "attention_out": "attention",
        "coefficients": "coeff",
        "ffn_fn": "fn",
        "ffn_scale": "scale",
        "ffn_bias": "bias",
        "ffn_gamma": "gamma",
    }
    inputs = dict(inputs)
    for old, new in aliases.items():
        if old in inputs:
            inputs[new] = inputs[old]
    if "native_root" in inputs:
        root = Path(inputs["native_root"])
        inputs.update(
            fn=np.fromfile(root / "ffn-hc-950/fn.bin", "<f4").reshape(24, 4, 5120),
            scale=np.fromfile(root / "ffn-hc-950/scales.bin", "<f4"),
            bias=np.fromfile(root / "ffn-hc-950/base.bin", "<f4"),
            gamma=np.fromfile(root / "norm-a3-D105/gamma.bin", "<u2"),
        )
    live, writes = [], []
    # Source input bindings are read-only; private outputs and observations are writable.
    for name, offset, size in [
        ("residual", L.RESIDUAL, 4096),
        ("attention", L.ATTENTION, 1024),
        ("coeff", L.COEFF, 768),
        ("fn", L.FN, 32768),
        ("scale", L.SCALE, 12),
        ("bias", L.BIAS, 96),
        ("gamma", L.GAMMA, 10240),
    ]:
        value = resident(name)
        endpoints = isinstance(value, (tuple, list)) and value and isinstance(value[0], tensor_transfer.Endpoint)
        if endpoints and len(value) != 80:
            raise ValueError(f"{name}: resident owner count differs from the source deployment")
        for rank in range(80):
            target = endpoint(rank, offset, size)
            if endpoints:
                source = value[rank]
                if not isinstance(source, tensor_transfer.Endpoint) or source.nbytes != size:
                    raise ValueError(f"{name}: resident field extent differs from the source deployment")
                live.append((f"{name}[{rank}]", source))
                if host_binding.same_span(source, target):
                    continue
            writes.append((f"{name}[{rank}]", target))
    for rank in range(80):
        for name, offset, size in [
            ("z", L.Z, 4096),
            ("work", L.WORK, 6144),
            ("statistics", L.STATISTICS, 1024),
            ("ffn_coeff", L.FFN_COEFF, 768),
            ("norm", L.NORM, 1024),
            ("observations", L.OBS, 17920),
        ]:
            writes.append((f"{name}[{rank}]", endpoint(rank, offset, size)))
    host_binding.validate(memories, device_ids, live=live, writes=writes)
    for address in addresses:
        upload(worker, address + L.OBS, bytes(17920))

    for rank in range(80):
        for name, offset, size in (
            ("residual", L.RESIDUAL, 4096),
            ("attention", L.ATTENTION, 1024),
            ("coeff", L.COEFF, 768),
            ("fn", L.FN, 32768),
            ("scale", L.SCALE, 12),
            ("bias", L.BIAS, 96),
            ("gamma", L.GAMMA, 10240),
        ):
            value = resident(name)
            if isinstance(value, (tuple, list)) and value and isinstance(value[0], tensor_transfer.Endpoint):
                put(rank, offset, value[rank], size)
                continue
            value = np.asarray(value)
            if name in ("residual", "attention"):
                payload = _bf(value[..., 64 * rank : 64 * rank + 64])
            elif name == "fn":
                local = value[..., 64 * rank : 64 * rank + 64].copy()
                bits = local.astype("<f4").view("<u4")
                packed = (bits + np.uint32(0x1000)) & np.uint32(0xFFFFE000)
                rounded = np.where((bits & 0x7F800000) == 0x7F800000, bits, packed).view("<f4")
                full = np.zeros((4, 64, 32), "<f4")
                full[:, :, :24] = rounded.transpose(1, 2, 0)
                payload = full.tobytes()
            elif name == "gamma":
                payload = _bf(value)
            else:
                payload = _bytes(value, "<f4")
            put(rank, offset, payload, size)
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
        cursor,
        tuple(device_ids),
        dependencies=tuple(dependencies),
    )
    if edges:
        result.transfers = tensor_transfer.prepare(worker, edges, memories, global_offset=cursor, device_ids=device_ids)
        result.next_global_offset = result.transfers.next_global_offset
        result.transfer_program = tensor_transfer.build(build_dir=build_dir, pto_isa_root=pto_isa_root)

    return result
