# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original 120-way N16 vocabulary deployment with common mixed source access."""

from dataclasses import dataclass

import numpy as np
from simpler.task_interface import TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.dsv41.common import host_binding
from tests.st.wse.host_build_graph.dsv41.common.exchange import (
    native as exchange,
)
from tests.st.wse.host_build_graph.dsv41.common.host_binding import encode_bf16
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import (
    Endpoint,
)

VOCAB = 129280
HIDDEN = 5120
CORES = 120


@dataclass
class Binding:
    arguments: tuple
    fields: dict
    peers: object
    publication: object
    widths: tuple
    placement: tuple
    next_global_offset: int

    def launch(self, orch, handles, publication_handles, config, *, dependencies=()):
        ready = self.publication.launch(orch, publication_handles, config, dependencies=dependencies)
        for args in self.arguments:
            for dependency in ready:
                args.add_dep(dependency)
        return (orch.submit_next_level_group(handles[30], list(self.arguments), config, workers=list(range(4))),)


def prepare(worker, inputs, *, memories=None, device_ids=(0, 1, 2, 3), global_offset=0x70000000):
    devices = tuple(device_ids)
    memories = tuple(memories or (worker.device_memory(worker_id=child) for child in range(4)))
    if len(devices) != 4 or len(set(devices)) != 4:
        raise ValueError("LM head requires four Devices")
    widths = tuple(16 * ((rank + 1) * (VOCAB // 16) // CORES - rank * (VOCAB // 16) // CORES) for rank in range(CORES))
    boundaries = np.r_[0, np.cumsum(widths)]
    weight = inputs["w"]
    if not isinstance(weight, dict) and np.asarray(weight).shape != (VOCAB, HIDDEN):
        raise ValueError("expected BF16 [vocab,hidden] weight")
    if np.asarray(inputs["x"]).shape != (8, HIDDEN):
        raise ValueError("expected X[8,5120]")
    live, writes = [], []
    for rank, width in enumerate(widths):
        child, core = rank % 4, rank // 4
        offset = 0x10000
        for name, size in (
            ("source", 8 * HIDDEN * 2),
            ("offsets", 16 * 8 * 4),
            ("partial", 8 * width * 2),
            ("w", width * HIDDEN * 2),
            ("observations", 4 * 56 + 4 * 32),
        ):
            if name == "w" and isinstance(weight, dict):
                endpoint = weight[rank]
                if not isinstance(endpoint, Endpoint) or (
                    endpoint.child,
                    endpoint.core,
                    endpoint.device_id,
                    endpoint.nbytes,
                ) != (child, core, devices[child], size):
                    raise ValueError("LM weight binding differs from actual N16 owner")
                live.append((f"weight[{rank}]", endpoint))
                continue
            writes.append(
                (
                    f"{name}[{rank}]",
                    Endpoint(
                        memories[child].get_base_addr(coreid=core) + offset,
                        size,
                        child,
                        core,
                        devices[child],
                    ),
                )
            )
            offset += (size + 63) // 64 * 64
    host_binding.validate(memories, devices, live=live, writes=writes)
    fields = {}
    placement = []
    for rank, width in enumerate(widths):
        child, core = rank % 4, rank // 4
        placement.append((child, core, devices[child]))
        offset = 0x10000
        for name, size, payload in (
            ("source", 8 * HIDDEN * 2, encode_bf16(inputs["x"]) if rank == 0 else None),
            (
                "offsets",
                16 * 8 * 4,
                (2 * (np.arange(16, dtype="<u4")[:, None] + np.arange(8, dtype="<u4") * width)).tobytes(),
            ),
            ("partial", 8 * width * 2, None),
            (
                "w",
                width * HIDDEN * 2,
                None
                if isinstance(weight, dict)
                else encode_bf16(np.ascontiguousarray(weight[int(boundaries[rank]) : int(boundaries[rank + 1])])),
            ),
            ("observations", 4 * 56 + 4 * 32, None),
        ):
            if name == "w" and isinstance(weight, dict):
                endpoint = weight[rank]
                if (
                    endpoint.child,
                    endpoint.core,
                    endpoint.device_id,
                    endpoint.nbytes,
                ) != (
                    child,
                    core,
                    devices[child],
                    size,
                ):
                    raise ValueError("LM weight binding differs from actual N16 owner")
                fields[rank, name] = endpoint
                continue
            address = memories[child].get_base_addr(coreid=core) + offset
            offset += (size + 63) // 64 * 64
            fields[rank, name] = Endpoint(address, size, child, core, devices[child])
            exchange.upload(worker, address, bytes(size) if payload is None else payload)
    peers, publication = exchange.prepare_publication(
        worker,
        [fields[0, "source"]],
        memories,
        consumer_devices=devices,
        global_offset=global_offset,
        device_ids=devices,
    )
    arguments = []
    for child in range(4):
        args = TaskArgs()
        for rank in range(child, CORES, 4):
            for name, tag in (
                ("source", TensorArgType.INPUT),
                ("offsets", TensorArgType.INPUT),
                ("partial", TensorArgType.INOUT),
                ("w", TensorArgType.INPUT),
            ):
                args.add_tensor(fields[rank, name].tensor(), tag)
            args.add_tensor(peers.endpoints[child], TensorArgType.INPUT)
            args.add_tensor(fields[rank, "observations"].tensor(), TensorArgType.INOUT)
        args.add_scalar(30)
        args.add_scalar(child)
        arguments.append(args)
    return Binding(
        tuple(arguments),
        fields,
        peers,
        publication,
        widths,
        tuple(placement),
        publication.next_global_offset,
    )
