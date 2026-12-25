# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Real QA shard production and independently observable resident fixture inputs."""

from dataclasses import dataclass

import numpy as np
from simpler.task_interface import DataType

from tests.st.wse.host_build_graph.dsv41.common import indexer_runtime
from tests.st.wse.host_build_graph.dsv41.common.deployment import allocate_frames
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.common.topology import interleaved_owner, physical_core_id
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration.qa_norm_input import pending_source
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm import program as qa_norm


@dataclass(frozen=True)
class Binding:
    qa: object
    qr_source: dict
    norm: tuple
    latent: dict
    outputs: dict
    frames: tuple
    image: object


def prepare(batch, inputs, *, device_ids=(0,), placement=None):
    devices = tuple(device_ids)
    if len(devices) != 1:
        raise ValueError("LI chain requires one Device")
    cores = tuple(physical_core_id(interleaved_owner(r), placement) for r in range(80))
    qa = qa_norm.prepare(
        batch.worker,
        dict(qa=np.full((8, 1280), 0x3F80, "<u2"), gamma=inputs["q_inputs"]["qr"][0]),
        device_ids=devices,
        cores=placement,
        batch=batch,
        publish_bf16=False,
    )
    qr = pending_source(qa)
    fields = []

    def field(name, addr, c, k, data):
        view = batch.view(addr.tensor(data.shape, DataType.BFLOAT16), child=c, core=k, address=addr)
        if view.device != devices[c] or data.dtype != np.dtype("<u2"):
            raise ValueError("resident LI input requires its BF16 owner")
        batch.input(view, data=data.tobytes())
        fields.append(dict(name=name, child=c, core=k, device=devices[c], address=addr.base, bytes=view.nbytes))
        return view, Endpoint(addr, view.nbytes, c, k, devices[c])

    buffers, _ = allocate_frames(batch, cores, 1024)
    norm = []
    normalized = []
    for r in range(80):
        k = cores[r]
        operand, ep = field(f"norm[{r}]", buffers[r], 0, k, inputs["weight_inputs"][r]["x"])
        norm.append(operand)
        normalized.append(ep)
    k = cores[64]
    blocks, _ = allocate_frames(batch, (k,), 8192)
    value, ep = field("latent", blocks[0], 0, k, inputs["k_inputs"]["x"])
    latent = dict(owner=64, endpoint=ep, rows=8, cols=512, row_stride=1024, dtype="bf16", operand=value)
    outputs = dict(
        bound_qr_payload=tuple(s["payload"] for s in qr["shards"][:10]),
        bound_qr_scale=tuple(s["scale"] for s in qr["shards"][:10]),
        bound_normalized_x=tuple(normalized),
        bound_latent_output=(ep,),
    )
    qa_sources = (ep for group in qa.inputs.values() for ep in group.values())
    image = indexer_runtime.read_image(batch, operands=(*normalized, *qa_sources))
    return Binding(qa, qr, tuple(norm), latent, outputs, tuple(fields), image)
