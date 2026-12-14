# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original bound QA producer and test-only normalized-X/latent fixture copies."""

from dataclasses import dataclass

import numpy as np
from simpler.task_interface import TaskHandle

from tests.st.wse.host_build_graph.dsv41.common import host_binding, tensor_transfer
from tests.st.wse.host_build_graph.dsv41.common.deployment import require_die
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Edge, Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm import program as qa_norm
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm.kernels.orchestration.layout import ARENA_BYTES


@dataclass
class Binding:
    qa: object
    fixture: object
    qr_source: dict
    weight_source: dict
    k_source: dict
    outputs: dict
    frames: tuple

    def register(self, worker, qa_callable, transfer_program):
        return worker.register(qa_callable), transfer_program.register(worker, self.fixture.counts)

    def launch(self, orch, handles, config):
        qr = self.qa.launch(orch, handles[0], config)
        assert isinstance(qr, TaskHandle)
        fixtures = self.fixture.launch(orch, handles[1], config, dependencies=(qr,))
        return dict(qr_dependencies=(qr,), weight_dependencies=fixtures, k_dependencies=fixtures)


def prepare(worker, inputs, *, device_ids=(0, 1, 2, 3), offset=0, global_offset=0x40000000):
    devices = tuple(device_ids)
    memories = require_die(worker, devices)
    fixture_offset = offset + 0x10000
    writes, uploads, frames = [], [], []
    norm, norm_input = {}, {}
    latent = latent_input = None
    for owner in range(80):
        child, core = owner % 4, owner // 4
        base = memories[child].get_base_addr(coreid=core)
        writes.append((f"qa[{owner}]", Endpoint(base + offset, ARENA_BYTES, child, core, devices[child])))
        norm_input[owner] = Endpoint(base + fixture_offset, 1024, child, core, devices[child])
        norm[owner] = Endpoint(base + fixture_offset + 1024, 1024, child, core, devices[child])
        writes.extend(((f"norm_input[{owner}]", norm_input[owner]), (f"norm_output[{owner}]", norm[owner])))
        uploads.extend(
            (
                (norm_input[owner].address, inputs["weight_inputs"][owner]["x"].tobytes()),
                (norm[owner].address, bytes([0xA5]) * 1024),
            )
        )
        if owner == 64:
            latent_input = Endpoint(base + fixture_offset + 2048, 8192, child, core, devices[child])
            latent = Endpoint(base + fixture_offset + 10240, 8192, child, core, devices[child])
            writes.extend((("latent_input", latent_input), ("latent_output", latent)))
            uploads.extend(
                ((latent_input.address, inputs["k_inputs"]["x"].tobytes()), (latent.address, bytes([0xA5]) * 8192))
            )
    host_binding.validate(memories, devices, live=(), writes=writes)
    qa = qa_norm.deploy(
        worker,
        dict(qa=np.full((8, 1280), 0x3F80, "<u2"), gamma=inputs["q_inputs"]["qr"][0]),
        device_ids=devices,
        workspace_offset=offset,
    )
    for address, payload in uploads:
        upload(worker, address, payload)
    edges = [Edge(norm_input[owner], norm[owner]) for owner in range(80)]
    edges.append(Edge(latent_input, latent))
    fixture = tensor_transfer.prepare(worker, edges, memories, global_offset=global_offset, device_ids=devices)
    qr = qa.output_endpoints
    qr_source = dict(
        shape=[8, 1280],
        scale_shape=[8, 40],
        ready_after_task=0,
        allocations=[
            (owner, endpoint) for owner in range(80) for endpoint in (qr["qr_codes"][owner], qr["qr_scales"][owner])
        ],
        shards=[
            dict(
                owner=owner,
                row=owner // 10,
                column=128 * (owner % 10),
                payload=qr["qr_codes"][owner],
                scale=qr["qr_scales"][owner],
            )
            for owner in range(80)
        ],
    )
    weight_source = dict(
        shape=[8, 5120],
        dtype="bf16",
        producer_stage=0,
        shards=[
            dict(owner=owner, column=64 * owner, shape=[8, 64], endpoint=endpoint, row_stride_bytes=128)
            for owner, endpoint in norm.items()
        ],
    )
    k_source = dict(owner=64, endpoint=latent, rows=8, cols=512, row_stride=1024, dtype="bf16", ready_after_task=0)
    for name, endpoint in writes:
        frames.append(
            dict(
                name=name,
                child=endpoint.child,
                core=endpoint.core,
                device=endpoint.device_id,
                address=endpoint.address.base,
                bytes=endpoint.nbytes,
            )
        )
    outputs = dict(
        bound_qr_payload=tuple(qr["qr_codes"][owner] for owner in range(10)),
        bound_qr_scale=tuple(qr["qr_scales"][owner] for owner in range(10)),
        bound_normalized_x=tuple(norm.values()),
        bound_latent_output=(latent,),
    )
    return Binding(qa, fixture, qr_source, weight_source, k_source, outputs, tuple(frames))
