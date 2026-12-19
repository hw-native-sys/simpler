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
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.dsv41.common import host_binding
from tests.st.wse.host_build_graph.dsv41.common.deployment import core_lists, pack_core_list, require_die
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm import program as qa_norm


@dataclass
class Binding:
    qa: object
    fixture: tuple
    cores: tuple
    qr_source: dict
    weight_source: dict
    k_source: dict
    outputs: dict
    frames: tuple

    def register(self, worker, qa_program, fixture_callable):
        return worker.register(qa_program), worker.register(fixture_callable)

    def launch(self, orch, handles, config):
        qa_handle, fixture_handle = handles
        qr = qa_norm.invoke(orch, qa_handle, self.qa, config)
        tasks = []
        for child, arenas in enumerate(self.fixture):
            task = TaskArgs()
            for arena in arenas:
                task.add_tensor(arena, TensorArgType.INOUT)
            task.add_scalar(child)
            for word in pack_core_list(self.cores[child]):
                task.add_scalar(word)
            task.add_dep(qr)
            tasks.append(task)
        fixture = orch.submit_next_level_group(fixture_handle, tasks, config, workers=list(range(4)))
        return dict(qr_dependencies=(qr, fixture), weight_dependencies=(fixture,), k_dependencies=(fixture,))


def prepare(worker, inputs, *, device_ids=(0, 1, 2, 3), offset=0, placement=None):
    devices = tuple(device_ids)
    memories = require_die(worker, devices)
    fixture_offset = offset + 0x10000
    writes, uploads, frames = [], [], []
    norm, norm_input = {}, {}
    latent = latent_input = None
    cores = core_lists(placement, 20)
    for owner in range(80):
        child = owner % 4
        core = cores[child][owner // 4]
        base = memories[child].get_base_addr(coreid=core)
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
    qa = qa_norm.prepare(
        worker,
        dict(qa=np.full((8, 1280), 0x3F80, "<u2"), gamma=inputs["q_inputs"]["qr"][0]),
        device_ids=devices,
        cores=cores,
    )
    live = []
    for rank in range(80):
        child = rank % 4
        core = cores[child][rank // 4]
        arena = host_binding.tensor_endpoint(
            qa["allocations"][child][core].tensor((qa["allocations"][child][core].nbytes,), DataType.UINT8),
            memories[child],
            child=child,
            core=core,
            device_id=devices[child],
        )
        live.append((f"qa[{rank}]", arena))
    host_binding.validate(memories, devices, live=live, writes=writes)
    for address, payload in uploads:
        upload(worker, address, payload)
    fixture = tuple(
        tuple(
            norm_input[rank].address.tensor(shapes=(9216 if rank == 64 else 1024,), dtype=DataType.BFLOAT16)
            for rank in range(child, 80, 4)
        )
        for child in range(4)
    )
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
        producer_stage=1,
        shards=[
            dict(owner=owner, column=64 * owner, shape=[8, 64], endpoint=endpoint, row_stride_bytes=128)
            for owner, endpoint in norm.items()
        ],
    )
    k_source = dict(owner=64, endpoint=latent, rows=8, cols=512, row_stride=1024, dtype="bf16", ready_after_task=1)
    for name, endpoint in live + writes:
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
    return Binding(qa, fixture, cores, qr_source, weight_source, k_source, outputs, tuple(frames))
