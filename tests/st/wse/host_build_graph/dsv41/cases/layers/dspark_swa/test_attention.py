# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Draft K7 history, attention and HC numerical and synchronization checks."""

import json
import os
import uuid

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from simpler_setup.tools.wse.barrier_records import associate, read_records
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.layers.dspark_swa.attention import (
    check_attention_tasks,
    make_params,
    reference,
)
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.host_binding import encode_bf16, preparation, window_tensor
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.common.topology import DEFAULT_CORE_IDS, interleaved_owner
from tests.st.wse.host_build_graph.dsv41.layers.dspark_swa import attention, program
from tests.st.wse.host_build_graph.dsv41.layers.retirement import Calls

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _check(actual, expected, params, n):
    slots = params["slots"]
    mask = np.any(actual["window"] != params["initial"], axis=1)
    np.testing.assert_array_equal(np.flatnonzero(mask), np.sort(np.r_[slots[8 : 8 + n], slots[16:]]))
    np.testing.assert_array_equal(actual["window"], expected["window"])
    np.testing.assert_array_equal(actual["history"], expected["history"][slots[: 8 + n]])
    for key in ("swa", "post_z", "xffn", "ffn_coeff"):
        for row, (a, b) in enumerate(zip(actual[key][:7], expected[key][:7], strict=True)):
            diff = np.linalg.norm(a.astype("f8") - b)
            norm = np.linalg.norm(b.astype("f8"))
            assert np.isfinite(a).all() and diff <= 0.008 * norm, (key, row, diff, norm)
    np.testing.assert_array_equal(actual["swa"][7], 0)


def _upload(worker, inputs, x, pre, c):
    for i, (x_ep, mix_ep, c_ep) in enumerate(zip(*inputs, strict=True)):
        cols = slice(i * 64, (i + 1) * 64)
        upload(worker, x_ep.address, encode_bf16(x[..., cols]))
        upload(worker, mix_ep.address, pre.tobytes())
        upload(worker, c_ep.address, encode_bf16(c[:, cols]))


def _prepare(worker, cores, n, params, kernels, path):
    calls = Calls(worker)
    memory = worker.device_memory()
    args = TaskArgs()
    for core in cores:
        args.add_tensor(window_tensor(memory.get_base_addr(coreid=core)), TensorArgType.INOUT)
    with preparation(worker) as batch:
        owners = tuple(cores[interleaved_owner(r)] for r in range(80))
        padding = memory.alloc_local((cores[20],), shape=(512,), dtype=DataType.UINT8)
        batch.callback(memory.free_local, padding)
        inputs = []
        for size in (4096, 128, 1024):
            buffers = memory.alloc_local(owners, shape=(size,), dtype=DataType.UINT8)
            batch.callback(memory.free_local, buffers)
            inputs.append(
                tuple(
                    Endpoint(a, size, 0, core, worker._config["device_id"])
                    for core, a in zip(owners, buffers, strict=True)
                )
            )
        b = attention.prepare(batch, *inputs, n, params, rows=program.layout(n), placement=cores)
        chip = attention.build(b, *inputs, kernels=kernels, build_dir=path)
        handle = worker.register(chip)
        calls.batch_registration(batch, handle)
    return inputs, b, calls, batch, handle, args


def _check_history(worker, b, n, replay, expected):
    records = b["history"]["bindings"].records
    tags = [t["tag"] for t in records["history_qkv"]["tensors"]]
    assert tags == [TensorArgType.INOUT.value] * 40
    assert len(records["history_qkv"]["scalars"]) == 6 and records["history_cache"]["scalars"][-1] == n
    assert b["front"]["bindings"].records["cache"]["scalars"][-1] == 7
    hidden = b["history"]["qkv"]["activations"]["hidden"]
    assert len({ep.offset for ep in hidden}) > 1
    for scratch in b["history"]["workspace"][80:]:
        np.testing.assert_array_equal(read(worker, scratch, "<u4", (-1,))[:2], [2048 * replay] * 2)
    replicas = b["history"]["cache"].output_endpoints["window"]
    for endpoint in replicas.values():
        np.testing.assert_array_equal(read(worker, endpoint, "u1", (256, 544)), expected["window"])


def test_draft_attention(tmp_path, st_platform, st_device_ids, monkeypatch, dsv41_compilation_cache):
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    rng = np.random.default_rng(456)
    x = bf16(rng.standard_normal((8, 4, 5120)))
    pre = rng.uniform(0.15, 0.85, (8, 4)).astype("f4")
    c = bf16(rng.standard_normal((8, 5120)))
    kernels = attention.children(build_dir=tmp_path / "kernels")
    assert len(kernels) == len({k for k, _ in kernels}) and {229, 231} <= {k for k, _ in kernels}
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        for layer, n in enumerate((4, 1, 8)):
            cores = list(DEFAULT_CORE_IDS)
            if layer == 0:
                cores[0], cores[-1] = cores[-1], cores[0]
                cores[20], cores[-2] = cores[-2], cores[20]
            params = make_params(layer)
            expected = reference(x, pre, c, n, params)
            folder = tmp_path / f"layer{layer}"
            inputs, b, calls, batch, handle, args = _prepare(worker, tuple(cores), n, params, kernels, folder)
            try:

                def run(name, query, candidate):
                    path = folder / name
                    config = CallConfig()
                    config.output_prefix = str(path)
                    config.enable_dep_gen = True
                    _upload(worker, inputs, query, pre, candidate)
                    calls.complete(batch.launch(handle, args, config), batch=batch)
                    return attention.collect(worker, b, diagnostics=True)

                padded = c.copy()
                padded[n:] = 0
                actual = run("query", x, padded)
                _check(actual, expected, params, n)
                _check_history(worker, b, n, 1, expected)
                path = folder / "query"
                graph = json.loads((path / "deps.json").read_bytes())
                events, headers, issues = read_records(
                    path, folders=[path], capture_id=os.environ["SIMPLER_WSE_MEMORY_CAPTURE_ID"]
                )
                stamps, rounds = associate(events, issues)
                assert not issues and len(headers) == 1, issues
                check_attention_tasks(graph, stamps, rounds, st_device_ids[0], placement=cores)
                if layer == 0:
                    changed = x.copy()
                    changed[7] *= -4
                    replay = run("pad", changed, c)
                    _check_history(worker, b, n, 2, expected)
                    for key in ("swa", "post_z", "xffn", "ffn_coeff"):
                        np.testing.assert_array_equal(replay[key][:7], actual[key][:7])
                    changed[6] *= -1
                    late = run("late", changed, c)
                    assert not np.array_equal(late["swa"][0], actual["swa"][0])
            finally:
                batch.close()
            assert calls.cleanup_error is None
