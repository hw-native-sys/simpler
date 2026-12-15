# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Window-only source adapter with SRAM query/window inputs."""

from collections.abc import Mapping

import numpy as np
from simpler.task_interface import DataType

from .....common import host_binding
from .....common.deployment import require_die
from .....common.tensor_transfer import Endpoint
from ....sparse_attn.kernels.orchestration.deploy import bind_chained, placement, upload
from ....sparse_attn.kernels.orchestration.layout import WORKSPACE_BYTES


def deploy(worker, inputs, *, device_ids=(0, 1, 2, 3), workspace_offset=0):  # noqa: PLR0912
    inputs = dict(inputs)
    if "q" in inputs:
        inputs["query"] = inputs.pop("q")
    if "visible" in inputs:
        inputs["slots"] = inputs.pop("visible")
    memories = require_die(worker, device_ids)
    bindings, workspaces = {}, {}
    linked = inputs.get("cache_bindings")

    def raw(name):
        value = inputs[name]
        return value.data if hasattr(value, "axes") else value

    live, writes = [], []
    for token in range(8):
        child = token // 2
        for half in range(2):
            for lane in range(5):
                key = token, half, lane
                _, core = placement(*key, device_ids)
                base = memories[child].get_base_addr(coreid=core) + workspace_offset
                writes.append(
                    (
                        f"attention_workspace{key}",
                        Endpoint(base, WORKSPACE_BYTES, child, core, device_ids[child]),
                    )
                )
                cursor = WORKSPACE_BYTES
                if linked is None:
                    for name, size in (
                        ("query", 32 * 512 * 2),
                        ("window", np.asarray(raw("window")).nbytes),
                    ):
                        writes.append(
                            (
                                f"{name}{key}",
                                Endpoint(base + cursor, size, child, core, device_ids[child]),
                            )
                        )
                        cursor += (size + 63) // 64 * 64
                else:
                    for name, minimum in (
                        (
                            "query",
                            (32 if linked[key].get("query_compact", True) else 128) * 512 * 2,
                        ),
                        ("window", 256 * 544),
                    ):
                        source = linked[key][name]
                        if (
                            not isinstance(source, Endpoint)
                            or (source.child, source.core, source.device_id) != (child, core, device_ids[child])
                            or source.nbytes < minimum
                        ):
                            raise ValueError("resident source must retain complete original per-Core FA placement")
                        live.append((f"{name}{key}", source))
                for name, size in (
                    (
                        "sink",
                        np.asarray(raw("sink"))[32 * half : 32 * (half + 1)].nbytes,
                    ),
                    ("positions", 128 * 4),
                ):
                    writes.append(
                        (
                            f"{name}{key}",
                            Endpoint(base + cursor, size, child, core, device_ids[child]),
                        )
                    )
                    cursor += (size + 63) // 64 * 64
    host_binding.validate(memories, device_ids, live=live, writes=writes)

    for token in range(8):
        child = token // 2
        for half in range(2):
            for lane in range(5):
                key = token, half, lane
                _, core = placement(*key, device_ids)
                base = memories[child].get_base_addr(coreid=core) + workspace_offset
                workspaces[key] = base
                cursor = WORKSPACE_BYTES

                def alloc(data, dtype):
                    nonlocal cursor
                    data = np.ascontiguousarray(data)
                    address = base + cursor
                    cursor += (data.nbytes + 63) // 64 * 64
                    upload(worker, address, data)
                    return address.tensor(shapes=data.shape, dtype=dtype)

                if linked is None:
                    query = alloc(
                        np.asarray(raw("query"), "<u2")[token, 32 * half : 32 * (half + 1)],
                        DataType.BFLOAT16,
                    )
                    window = alloc(raw("window"), DataType.UINT8)
                    compact = True
                else:
                    fields = linked[key]
                    query, window = fields["query"], fields["window"]
                    compact = fields.get("query_compact", True)
                    for endpoint in (query, window):
                        if not isinstance(endpoint, Endpoint):
                            raise ValueError("resident query/window require actual producer Endpoints")
                        if (endpoint.child, endpoint.core, endpoint.device_id) != (
                            child,
                            core,
                            device_ids[child],
                        ):
                            raise ValueError("resident source must follow the original per-Core FA input placement")
                    query = query.tensor(
                        shapes=(32, 512) if compact else (128, 512),
                        dtype=DataType.BFLOAT16,
                    )
                    window = window.tensor(shapes=(256, 544), dtype=DataType.UINT8)
                positions = np.full(128, -1, "<i4")
                selected = np.array_split(raw("slots")[token], 5)[lane]
                positions[: len(selected)] = selected
                bindings[key] = dict(
                    query=query,
                    query_compact=compact,
                    chained=True,
                    has_selection=0,
                    window=window,
                    sink=alloc(
                        np.asarray(raw("sink"))[32 * half : 32 * (half + 1)],
                        DataType.FLOAT32,
                    ),
                    positions=alloc(positions, DataType.INT32),
                    count=len(selected),
                    mode=0,
                )
    return bind_chained(worker, bindings, workspaces=workspaces, device_ids=device_ids, online=False)


prepare_standalone = deploy
bind_resident = deploy


def prepare(worker, inputs, *, reservations, device_ids=(0, 1, 2, 3)):
    reservations.check_devices(device_ids)
    inputs = dict(inputs)
    query, window = inputs["query"], inputs["window"]
    keys = tuple((token, half, lane) for token in range(8) for half in range(2) for lane in range(5))
    if (
        not isinstance(query, Mapping)
        or not isinstance(window, Mapping)
        or set(query) != set(keys)
        or set(window) != set(keys)
    ):
        raise ValueError("resident SWA requires complete logical token/head-half/lane query and window bindings")
    linked = {key: dict(query=query[key], window=window[key], query_compact=True) for key in keys}
    places = tuple((token // 2, placement(token, half, lane, device_ids)[1]) for token, half, lane in keys)
    base = reservations.reserve(
        "swa",
        WORKSPACE_BYTES + 32 * 4 + 128 * 4,
        places,
        reason="resident query/window are upstream views; only workspace, sink and positions are deployed",
    )
    native = deploy(
        worker,
        dict(cache_bindings=linked, visible=inputs["visible"], sink=inputs["sink"]),
        device_ids=device_ids,
        workspace_offset=base,
    )
    roots = tuple(
        Endpoint(
            native.output_addresses[token, half],
            32 * 512 * 2,
            token // 2,
            placement(token, half, 0, device_ids)[1],
            device_ids[token // 2],
        )
        for token in range(8)
        for half in range(2)
    )
    reservations.omissions["swa_query_window_bytes_not_deployed"] = len(keys) * (32 * 512 * 2 + 256 * 544)
    return reservations.finish(native, dict(attention=roots))
