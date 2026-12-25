# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Standalone MLA Prolog on four Devices with resident replay and parallel QA and KV dispatch."""

import json
from graphlib import TopologicalSorter

from tests.st.wse.host_build_graph.dsv41.common.host_binding import tensor_endpoint
from tests.st.wse.host_build_graph.dsv41.operators.mla_prolog import program


def _output_endpoints(worker, binding):
    endpoints = {
        name: {
            rank: tensor_endpoint(
                view["tensor"],
                worker.device_memory(worker_id=view["child"]),
                child=view["child"],
                core=view["core"],
                device_id=view["device_id"],
            )
            for rank, view in owners.items()
        }
        for name, owners in program.output_bindings(binding).items()
    }
    endpoints["qr_scale_shards"] = binding["qa"].output_endpoints["qr_scales"]
    return endpoints


def _check_branches(trace, *, devices=4):
    graphs = list(trace.rglob("deps.json"))
    assert len(graphs) == devices
    for path in graphs:
        graph = json.loads(path.read_text())
        kernels = {str(t["task_id"]): t["kernel_ids"][0] for t in graph["tasks"]}
        query = 137 if 137 in kernels.values() else 17
        assert len(kernels) == 10 and set(kernels.values()) == {201, 229, 1, 14, 226, query, 216, 18, 20, 221}
        parents = {kernel: set() for kernel in kernels.values()}
        for edge in graph["edges"]:
            parents[kernels[str(edge["succ"])]].add(kernels[str(edge["pred"])])
        ancestors = {}
        for kernel in TopologicalSorter(parents).static_order():
            ancestors[kernel] = set(parents[kernel])
            for parent in parents[kernel]:
                ancestors[kernel].update(ancestors[parent])
        for chain in ((201, 1, 14, 226, query, 216), (201, 229, 18, 20, 221)):
            for source, target in zip(chain[:-1], chain[1:], strict=True):
                assert source in ancestors[target], (path, source, target)
        assert 229 not in ancestors[1] and 1 not in ancestors[229], path
        # The full-die gathers reuse Cores from both branches.
        for q in (1, 14, 226, query):
            for kv in (18, 20):
                assert q not in ancestors[kv] and kv not in ancestors[q], (path, q, kv)
