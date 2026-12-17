# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 private MLA/window with the real L2 selection and main cache."""

import numpy as np

from .....common.deployment import SOURCE_REVISION
from .....common.sparse_attn.fetch import fetch_attention
from .....common.tensor_transfer import Endpoint
from ....l0_swa.kernels.orchestration.deploy import (
    create_binding,
    input_window,
    output_ffn,
)

MIB = 1024 * 1024


def deploy(
    worker,
    inputs,
    *,
    built,
    build_dir,
    device_ids=(0, 1, 2, 3),
    global_offset=160 * MIB,
    config=None,
    pto_isa_root=None,
):
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    incoming = inputs["incoming"]
    native = incoming.get("resident")
    if native is not None:
        if (
            native["worker"] is not worker
            or native["layer"] != 2
            or native["source_revision"] != SOURCE_REVISION
            or native["completion"] is not native["storage"].completion
        ):
            raise ValueError("L3 resident input requires this Worker's actual source L2 outputs")
        if tuple(native["device_ids"]) != tuple(device_ids) or native["storage"].worker is not worker:
            raise ValueError("L3 resident predecessor storage belongs to another placement or Worker")
        if not np.array_equal(native["table"], incoming["table"]):
            raise ValueError("L3 resident pool page table differs from the golden-bound predecessor")
        native["completion"].wait(timeout=1200)
        if native["selection_run_id"] != native["pool_run_id"]:
            raise ValueError("L3 selection and main cache originate from different L2 runs")
    elif not incoming.get("provenance"):
        raise ValueError("L3 file-backed inputs require verified predecessor provenance")
    binding = create_binding(
        worker,
        built=built,
        build_dir=build_dir,
        device_ids=device_ids,
        global_offset=global_offset,
        config=config,
        pto_isa_root=pto_isa_root,
    )
    front = input_window(binding, dict(inputs, compensated_wq_b=True))
    linked = {}
    for token in range(8):
        for half in range(2):
            for lane in range(5):
                owner = 30 * (token // 2) + 6 * lane + 3 * (token % 2) + half
                linked[token, half, lane] = dict(
                    query=front.outputs["query"][owner],
                    window=front.outputs["window"][owner],
                    query_compact=True,
                )
    sparse = dict(inputs["attention"], c2_reuse=True, cache_bindings=linked, table=incoming["table"])
    if native is None:
        sparse.update(pool=incoming["pool"], ids=incoming["ids"])
    else:
        sparse.update(
            pool_binding=native["home_tensors"],
            pool_slots=native["pool_shape"][0],
            selection_sources=native["selection_sources"],
        )
    attention = fetch_attention(
        worker,
        sparse,
        device_ids=device_ids,
        workspace_offset=11 * MIB,
        gather=True,
        global_offset=binding.next_global_offset,
    )
    binding.stages["reuse"] = attention
    binding.next_global_offset = attention.next_global_offset
    handles = built["reuse"].register(worker, attention)
    config = binding.config_for("reuse")
    binding.complete(
        worker.submit(lambda orch, _args, _config: attention.launch(orch, handles, config)),
        registrations=(handles["fetch"], handles["attention"], *handles["exchange"].values()),
    )
    endpoints = tuple(
        Endpoint(
            attention.output_addresses[t, h],
            32768,
            t // 2,
            3 * (t % 2) + h,
            device_ids[t // 2],
        )
        for t in range(8)
        for h in range(2)
    )
    output_ffn(binding, dict(inputs, front=front, attention=endpoints), observe_wo=True)
    binding.outputs["window"] = tuple(front.outputs["window"][r] for r in sorted(front.outputs["window"]))
    binding.predecessor = native if native is not None else tuple(incoming["provenance"])
    return binding
