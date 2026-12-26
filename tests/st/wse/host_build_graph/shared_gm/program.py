# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare complete page operands; bind one explicit grant in a single root."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from simpler_setup import environment
from tests.st.wse.host_build_graph.scene_helpers import build_callable

PAGE_BYTES = os.sysconf("SC_PAGE_SIZE")
PAGE_WORDS = PAGE_BYTES // 4


@dataclass
class Binding:
    source: object
    output: object
    observation: object
    domain_id: int
    offset: int
    domain: object = None


def register(worker, platform):
    return worker.register(
        build_callable(
            platform,
            Path(__file__).parent / "kernels",
            "bound_orchestration.cpp",
            [D.IN, D.INOUT, D.INOUT, D.SCALAR, D.SCALAR, D.SCALAR],
            [("bound_kv.cpp", [D.IN, D.INOUT, D.INOUT, D.SCALAR, D.SCALAR])],
        )
    )


def prepare(worker, inputs, devices):
    page = PAGE_BYTES
    if inputs.shape != (PAGE_WORDS,) or inputs.dtype != "int32" or PAGE_WORDS % 128:
        raise ValueError("the page reader requires one page of complete 128-word int32 tiles")
    memory = worker.device_memory(worker_id=1)
    source = memory.get_base_addr(memory="global") + 2 * page
    target = worker.device_memory(worker_id=2)
    output = target.alloc_local((6,), shape=inputs.shape, dtype=DataType.INT32)[0]
    observation = target.alloc_local((6,), shape=(4,), dtype=DataType.UINT64)[0]
    host = worker.create_buffer(page)
    try:
        host.host_view()[:] = inputs.tobytes()
        worker.copy_to(source, host)
        host.host_view()[:] = bytes([0xA5]) * page
        worker.copy_to(output, host)
    finally:
        worker.release_buffer(host)
    config = json.loads((environment.PROJECT_ROOT / "src/wse/platform/config/default_simulation.json").read_text())
    return Binding(source, output, observation, devices[1] // config["hardware"]["devices_per_gm_domain"], 2 * page)


def arguments(binding, alias, mode, *, words=PAGE_WORDS):
    args = TaskArgs()
    args.add_tensor(alias.tensor(shapes=(words,), dtype=DataType.INT32), TensorArgType.INPUT)
    args.add_tensor(binding.output.tensor(shapes=(words,), dtype=DataType.INT32), TensorArgType.INOUT)
    args.add_tensor(binding.observation.tensor(shapes=(4,), dtype=DataType.UINT64), TensorArgType.INOUT)
    args.add_scalar(mode)
    args.add_scalar(binding.domain_id)
    args.add_scalar(binding.offset)
    return args


def submit(worker, entry, binding, config, *, mode=0):
    def root(orch, _args, _config):
        domain = orch.get_or_allocate_domain(
            name="kv",
            members=[1, 2],
            bindings={
                "kv": {"source": binding.source.tensor(shapes=(PAGE_WORDS,), dtype=DataType.INT32), "reader_ranks": [1]}
            },
            retain_after_run=True,
        )
        binding.domain = domain
        orch.submit_next_level(entry, arguments(binding, domain.member(1).buffers["kv"], mode), config, worker=2)

    return worker.submit(worker.register(root, kind="orch"))
