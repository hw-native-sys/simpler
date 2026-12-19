# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Resident Indexer launches shared by the source layers."""

from ..common import indexer_qw
from ..common.host_binding import LayerStage
from ..operators.mla_prolog.kernels.orchestration.deploy import norm_source, qr_source

MIB = 1024 * 1024


def projection_inputs(front, completion):
    weights = norm_source(front.outputs["norm"], completion)
    if isinstance(completion, LayerStage):
        weights.pop("completion")
        weights["producer_stage"] = completion.index
    return dict(
        qr_source=qr_source(front.qa.output_endpoints["qr_codes"], front.qa.output_endpoints["qr_scales"], completion),
        weight_source=weights,
    )


def project(binding, operands):
    built = binding.built["index_project"]
    index = indexer_qw.prepare(
        binding.worker,
        operands,
        built=built,
        resident_cores=120,
        scope_owners=range(120),
        offsets=dict(
            q=binding.offset("q", 34 * MIB),
            weights=binding.offset("weights", 36 * MIB),
            k=binding.offset("k", 38 * MIB),
            scan=binding.offset("scan", 39 * MIB),
        ),
        global_offset=binding.next_global_offset,
        device_ids=binding.device_ids,
        build_dir=binding.build_dir / "index_project",
        pto_isa_root=binding.pto_isa_root,
    )
    if binding.graph is not None:
        graph = binding.graph
        graph.append("q", *index.q_binding.native_tasks(built.q))
        graph.append("weights", *index.weight_binding.native_tasks(built.weights))
        graph.append("k", *index.k_binding.native_tasks(built.k))
        binding.stages["index_project"] = index
        binding.next_global_offset = index.next_global_offset
        return index
    registration = index.register(
        built,
        build_dir=binding.build_dir / "index_transport",
        pto_isa_root=binding.pto_isa_root,
    )

    def launch(orch, config, *, dependencies):
        return index.launch_into(
            orch,
            registration,
            config,
            qr_dependencies=dependencies,
            weight_dependencies=dependencies,
            k_dependencies=dependencies,
        )

    binding.enqueue("index_project", launch, registration.owned)
    binding.stages["index_project"] = index
    binding.next_global_offset = index.next_global_offset
    return index
