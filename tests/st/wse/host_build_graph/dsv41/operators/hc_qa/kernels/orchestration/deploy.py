# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original TP80 HC deployment with explicit native collective completion edges."""

from dataclasses import dataclass

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import host_binding, tensor_transfer
from .....common.deployment import core_lists, pack_core_list, require_die
from .....common.host_binding import encode_bf16, resident_dependencies
from .....common.peer_binding import prepare_peers as bind_peers
from .....common.tensor_transfer import Edge, Endpoint
from .layout import ARENA_BYTES, FIELDS

OPERANDS = ("x", "pre_mix", "fn", "gamma", "scales", "base", "wqa", "wscale")


def pack_hc_fn(local):
    bits = np.ascontiguousarray(local).view("<u4")
    rounded = (bits + np.uint32(0x1000)) & np.uint32(0xFFFFE000)
    weights = np.where((bits & 0x7F800000) == 0x7F800000, bits, rounded).view("<f4")
    high = (weights.view("<u4") >> 16).astype("<u2")
    high_value = (high.astype("<u4") << 16).view("<f4")
    low = ((weights - high_value).view("<u4") >> 16).astype("<u2")
    if not np.array_equal(high_value + (low.astype("<u4") << 16).view("<f4"), weights):
        raise ValueError("coefficient weights cannot be represented exactly by two BF16 operands")
    return np.stack((high, low)).reshape(2, 3, 8, 4, 64).transpose(3, 4, 1, 0, 2).tobytes()


def pack_hc_wscale(local):
    panels = np.full((40, 32, 4), 127, dtype=np.uint8)
    panels[:, :, :2] = local.reshape(40, 32, 2)
    return panels.tobytes()


@dataclass
class Binding:
    device_ids: tuple
    cores: tuple
    arenas: dict
    peers: object
    inputs: dict
    outputs: dict
    resident_transfer: object = None
    transfer_handles: object = None
    dependencies: tuple = ()
    rms_epsilon: float = 1e-6

    @property
    def next_global_offset(self):
        return self.resident_transfer.next_global_offset if self.resident_transfer else self.peers.next_global_offset

    @property
    def owned_transfer_handles(self):
        """Registrations owned until the real consumer run fence and cleanup."""
        return tuple(self.transfer_handles.values()) if self.transfer_handles else ()

    @property
    def input_endpoints(self):
        return self.inputs

    @property
    def output_endpoints(self):
        return self.outputs

    def add_phase(self, plan, phase):
        offset = FIELDS["fn"][0]
        epsilon = np.asarray(self.rms_epsilon, dtype="<f4").view("<u4").item()
        for child, chip in enumerate(plan.chips):
            blocks = []
            for local, core in enumerate(self.cores[child]):
                rank = 4 * local + child
                tensors = (
                    (self.arenas[rank] + offset).tensor(shapes=(ARENA_BYTES - offset,), dtype=DataType.UINT8),
                    self.peers.endpoints[child],
                    self.peers.transport[child],
                    self.inputs["x"][rank].tensor(),
                    self.inputs["pre_mix"][rank].tensor(),
                )
                blocks.append((core, tensors, (rank, phase, self.device_ids[child], epsilon)))
            chip.add(1, blocks, writes=(0, 2), groups=4)

    def _launch(self, orch, handle, config, phase, dependencies):
        arguments = []
        for child in range(4):
            args = TaskArgs()
            for local in range(20):
                rank = 4 * local + child
                offset = FIELDS["fn"][0]
                workspace = (self.arenas[rank] + offset).tensor(shapes=(ARENA_BYTES - offset,), dtype=DataType.UINT8)
                args.add_tensor(workspace, TensorArgType.INOUT)
                args.add_tensor(self.inputs["x"][rank].tensor(), TensorArgType.INPUT)
                args.add_tensor(self.inputs["pre_mix"][rank].tensor(), TensorArgType.INPUT)
            args.add_tensor(self.peers.endpoints[child], TensorArgType.INPUT)
            args.add_tensor(self.peers.transport[child], TensorArgType.INOUT)
            args.add_scalar(child)
            args.add_scalar(phase)
            args.add_scalar(np.asarray(self.rms_epsilon, dtype="<f4").view("<u4").item())
            for word in pack_core_list(self.cores[child]):
                args.add_scalar(word)
            for dependency in dependencies:
                args.add_dep(dependency)
            arguments.append(args)
        return orch.submit_next_level_group(handle, arguments, config, workers=list(range(4)))

    def launch_prepare_norm(self, orch, handle, config, *, dependencies=()):
        dependencies = tuple(dependencies) + self.dependencies
        if self.resident_transfer is not None:
            dependencies = self.resident_transfer.launch(orch, self.transfer_handles, config, dependencies=dependencies)
        ready = self._launch(orch, handle, config, 0, dependencies)
        reduced = self._launch(orch, handle, config, 1, (ready,))
        return self._launch(orch, handle, config, 2, (reduced,))

    def launch_finish(self, orch, handle, config, *, dependencies=()):
        projected = self._launch(orch, handle, config, 3, dependencies)
        reduced = self._launch(orch, handle, config, 4, (projected,))
        return self._launch(orch, handle, config, 5, (reduced,))

    def launch(self, orch, handle, config, *, dependencies=()):
        norm = self.launch_prepare_norm(orch, handle, config, dependencies=dependencies)
        return self.launch_finish(orch, handle, config, dependencies=(norm,))


def resident_endpoints(inputs):
    """Resolve HC input shards independently of the Host operands."""
    sources = {}
    for name in ("x", "pre_mix"):
        descriptor = inputs[name]
        if not isinstance(descriptor, dict):
            continue
        fields = {"endpoints", "completion"}
        if name == "x" and descriptor.get("host_initialized") is True and descriptor.get("completion") is None:
            fields.add("host_initialized")
        if set(descriptor) != fields:
            raise ValueError(f"resident HC {name} requires endpoints and a completion descriptor")
        endpoints = descriptor["endpoints"]
        if not isinstance(endpoints, tuple) or len(endpoints) != 80:
            raise ValueError(f"resident HC {name} requires eighty rank-ordered Endpoint objects")
        if any(not isinstance(endpoint, Endpoint) or endpoint.nbytes != FIELDS[name][1] for endpoint in endpoints):
            raise ValueError(f"resident HC {name} endpoint extent differs from its source shard")
        sources[name] = endpoints
    return sources


def bind_resident_inputs(inputs):
    sources = resident_endpoints(inputs)
    # A synchronous Host upload for an all-masked residual has no producer task.
    producers = {name: inputs[name] for name in sources if "host_initialized" not in inputs[name]}
    return sources, resident_dependencies(producers)


def _bind_shards(exposed, sources):
    edges = []
    for name, endpoints in sources.items():
        for rank, source in enumerate(endpoints):
            target = exposed[name][rank]
            if (source.child, source.core) == (target.child, target.core):
                exposed[name][rank] = source
            else:
                edges.append(Edge(source, target))
    return edges


def deploy_hc_qa(
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    workspace_offset=0,
    global_offset=64 * 1024 * 1024,
    built_transfers=None,
    composed=False,
    rms_epsilon=1e-6,
    cores=None,
):
    rms_epsilon = float(np.float32(rms_epsilon))
    if not np.isfinite(rms_epsilon) or rms_epsilon <= 0:
        raise ValueError("HC RMS epsilon must be finite and positive")
    if isinstance(inputs, tuple):
        inputs = dict(zip(OPERANDS, inputs[0], strict=True))
    if inputs.get("input_layout", "sharded") != "sharded":
        raise ValueError("HC requires sharded layout")
    sources, dependencies = bind_resident_inputs(inputs)
    memories = require_die(worker, device_ids)
    if workspace_offset < 0 or workspace_offset % 64:
        raise ValueError("HC workspace must be aligned")
    cores = core_lists(cores, 20)
    arenas = {}
    exposed = {name: {} for name in FIELDS}
    writes = []
    for rank in range(80):
        child = rank % 4
        core = cores[child][rank // 4]
        arena = memories[child].get_base_addr(coreid=core) + workspace_offset
        arenas[rank] = arena
        writes.append(
            (
                f"HC arena rank {rank}",
                Endpoint(
                    arena,
                    ARENA_BYTES,
                    child,
                    core,
                    device_ids[child],
                ),
            )
        )
        for name, (offset, size) in FIELDS.items():
            exposed[name][rank] = Endpoint(arena + offset, size, child, core, device_ids[child])
    edges = _bind_shards(exposed, sources)
    if edges and built_transfers is None and not composed:
        raise ValueError("cross-Core HC inputs require an independently built common transfer program")
    host_binding.validate(
        memories,
        device_ids,
        live=[
            (f"{name}[{rank}]", endpoint)
            for name, endpoints in sources.items()
            for rank, endpoint in enumerate(endpoints)
        ],
        writes=writes,
    )
    for rank in range(80):
        child = rank % 4
        core = cores[child][rank // 4]
        arena = arenas[rank]
        host = worker.create_buffer(ARENA_BYTES)
        try:
            host.host_view()[:] = bytes(ARENA_BYTES)
            parts = {
                "x": None
                if "x" in sources or inputs.get("x") is None
                else encode_bf16(np.asarray(inputs["x"])[..., 64 * rank : 64 * (rank + 1)]),
                "pre_mix": None if "pre_mix" in sources else np.asarray(inputs["pre_mix"], "<f4").tobytes(),
                "fn": pack_hc_fn(np.asarray(inputs["fn"])[..., 64 * rank : 64 * (rank + 1)]),
                "gamma": encode_bf16(np.asarray(inputs["gamma"])[64 * rank : 64 * (rank + 1)]),
                "scales": np.asarray(inputs["scales"], "<f4").tobytes(),
                "base": np.asarray(inputs["base"], "<f4").tobytes(),
                "wqa": np.asarray(inputs["wqa"])[..., 64 * rank : 64 * (rank + 1)]
                .T.reshape(64, 40, 32)
                .transpose(1, 0, 2)
                .tobytes(),
                "wscale": pack_hc_wscale(np.asarray(inputs["wscale"])[..., 2 * rank : 2 * (rank + 1)]),
                "cube_as": bytes([127]) * (8 * 4),
            }
            for name, payload in parts.items():
                if payload is None:
                    continue
                offset, size = FIELDS[name]
                if len(payload) != size:
                    raise ValueError(f"HC {name} shard has {len(payload)} bytes, expected {size}")
                host.shm.buf[offset : offset + size] = payload
            worker.copy_to(arena, host)
        finally:
            worker.release_buffer(host)
    peer_sources = tuple(
        Endpoint(arenas[rank], ARENA_BYTES, rank % 4, cores[rank % 4][rank // 4], device_ids[rank % 4])
        for rank in range(80)
    )
    peers = bind_peers(
        worker,
        peer_sources,
        memories,
        consumer_devices=device_ids,
        global_offset=global_offset,
        device_ids=device_ids,
    )
    resident_transfer = None
    transfer_handles = None
    if edges:
        resident_transfer = tensor_transfer.prepare(
            worker,
            edges,
            memories,
            device_ids=device_ids,
            global_offset=peers.next_global_offset,
        )
        if not composed:
            transfer_handles = built_transfers.register(worker, resident_transfer.counts)
    return Binding(
        tuple(device_ids),
        cores,
        arenas,
        peers,
        {name: exposed[name] for name in OPERANDS},
        {
            name: exposed[name]
            for name in (
                "x",
                "y",
                "norm",
                "q",
                "qscale",
                "coefficients",
                "qa",
                "cube_a",
                "cube_as",
            )
        },
        resident_transfer,
        transfer_handles,
        dependencies,
        rms_epsilon,
    )


def deploy(worker, inputs, **kwargs):
    return deploy_hc_qa(worker, inputs, **kwargs)


def prepare_resident(worker, inputs, **kwargs):
    return deploy_hc_qa(worker, inputs, **kwargs)


def launch(worker, handle, binding, config):
    return worker.submit(lambda orch, _args, _config: binding.launch(orch, handle, config))
