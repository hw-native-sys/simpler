# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native ordinary-Tensor bindings between original MLA, LI and scan stages."""

from .....common import host_binding, tensor_transfer
from .....common.deployment import LI_GROUPS, require_die

MIB = 1024 * 1024


def _transfer(binding, name, edges):
    memories = require_die(binding.worker, binding.device_ids)
    plan = tensor_transfer.prepare(
        binding.worker, edges, memories, global_offset=binding.next_global_offset, device_ids=binding.device_ids
    )
    handles = binding.built["front"]["transfers"].register(binding.worker, plan.counts)
    config = binding.config_for(name)
    binding.complete(
        binding.worker.submit(lambda orch, _args, _config: plan.launch(orch, handles, config)),
        registrations=tuple(handles.values()),
    )
    binding.stages[name] = plan
    binding.next_global_offset = plan.next_global_offset
    return plan


def _resident(binding, endpoints, shape, dtype):
    return dict(
        worker=binding.worker,
        memory="sram",
        device_ids=binding.device_ids,
        owners=tuple(endpoints),
        shape=shape,
        dtype=dtype,
        nbytes=next(iter(endpoints.values())).nbytes,
        addresses={r: e.address for r, e in endpoints.items()},
        endpoints=endpoints,
        completion=binding.completion,
    )


def projection_inputs(binding, front):
    """View the original MLA-owned full QR matrices without copying payloads."""
    return dict(
        norm=_resident(binding, front.outputs["norm"], (8, 64), "bf16"),
        qr_input=_resident(binding, front.outputs["qr_input"], (8, 1280), "u8"),
        qr_scales=_resident(binding, front.outputs["qr_scales"], (8, 40), "u8"),
    )


def distribute_scan_inputs(binding, projection, *, weight_dtype="bf16"):
    """Move actual dense Q/W outputs to every original token/stripe Core."""
    if weight_dtype not in ("bf16", "fp32"):
        raise ValueError("scan weight dtype must follow the original BF16 or FP32 contract")
    binding.completion.wait()
    memories = require_die(binding.worker, binding.device_ids)
    queries, weights, edges = {}, {}, []
    for token, group in enumerate(LI_GROUPS):
        for stripe, owner in enumerate(group):
            child, core = divmod(owner, 30)
            address = memories[child].get_base_addr(coreid=core) + binding.offset("scan", 39 * MIB)
            destination = tensor_transfer.Endpoint(address, 2176, child, core, binding.device_ids[child])
            width = 64 if weight_dtype == "bf16" else 128
            weight = tensor_transfer.Endpoint(address + 2176, width, child, core, binding.device_ids[child])
            if weight_dtype == "bf16":
                source = projection.q["queries"][token]
                source_weight = projection.weight.slice(token * 64, 64)
            else:
                source = projection["scan_q"]["endpoints"][owner]
                source_weight = projection["scan_weights"]["endpoints"][owner]
            queries[token, stripe] = destination
            weights[token, stripe] = weight
            edges.extend((tensor_transfer.Edge(source, destination), tensor_transfer.Edge(source_weight, weight)))
    live = [(f"source[{i}]", e.source) for i, e in enumerate(edges)]
    writes = [(f"destination[{i}]", e.target) for i, e in enumerate(edges)]
    host_binding.validate(memories, binding.device_ids, live=live, writes=writes)
    _transfer(binding, "distribute_scan_inputs", edges)
    return dict(scan_q=queries, scan_weights=weights, query_rows=1)
