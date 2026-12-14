# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original L25 private front, L20 cache plus L24 selection, and output sequence."""

from simpler.worker import RunHandle

from .....common.deployment import require_die as require_native_die
from .....common.tensor_transfer import Endpoint
from .....operators.c1_reuse_fa.kernels.orchestration.deploy import bind_resident as reuse
from ....l0_swa.program import create_binding, input_window, output_ffn

CORES = 120
MIB = 1024 * 1024


def require_die(worker, device_ids=(0, 1, 2, 3)):
    return require_native_die(worker, device_ids)


def deploy(  # noqa: PLR0912
    worker,
    inputs,
    *,
    built,
    build_dir,
    device_ids=(0, 1, 2, 3),
    global_offset=160 * MIB,
    config=None,
    pto_isa_root=None,
    stage_offsets=None,
):
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    incoming = inputs["incoming"]
    resident_fields = ("pool_binding", "combined_sources", "candidate_records", "selection_fa", "selection_sources")
    completion = incoming.get("completion")
    if any(name in incoming for name in resident_fields) and not isinstance(completion, RunHandle):
        raise ValueError("resident layer predecessors require their actual native whole-run completion")
    if completion is not None:
        completion.wait()
    if type(global_offset) is not int or global_offset < 0 or global_offset % 64:
        raise ValueError("layer GM start must be a nonnegative 64-byte-aligned byte offset")
    resident = any(name in incoming for name in resident_fields)
    high_watermark = incoming.get("global_high_watermark")
    if resident or high_watermark is not None:
        if type(high_watermark) is not int or high_watermark < 0 or high_watermark % 64:
            raise ValueError("resident predecessors require a nonnegative aligned GM high watermark")
        if "pool_binding" in incoming:
            pool = incoming["pool"]
            if not isinstance(pool, dict) or pool.get("memory") != "global" or pool.get("worker") is not worker:
                raise ValueError("resident pool must retain its original native GM binding in this Worker")
            start, size = pool.get("global_offset"), pool.get("nbytes")
            if type(start) is not int or type(size) is not int or start < 0 or size <= 0:
                raise ValueError("resident pool requires its actual GM byte offset and extent")
            if high_watermark < start + size:
                raise ValueError("resident GM high watermark does not cover the live predecessor pool")
        global_offset = max(global_offset, high_watermark)
    binding = create_binding(
        worker,
        built=built,
        build_dir=build_dir,
        device_ids=device_ids,
        global_offset=global_offset,
        config=config,
        pto_isa_root=pto_isa_root,
        stage_offsets=stage_offsets,
    )
    binding.resident_inputs = incoming
    binding.layer_contract = dict(
        dsv41_layer=inputs["options"]["layer"],
        predecessor_outputs=inputs.get("incoming", {}).get("provenance", []),
        task_traffic_peer_bytes=True,
        max_steps=inputs["options"].get("step_budget", 2_000_000_000),
    )
    cache = input_window(binding, dict(inputs, compensated_wq_b=True))
    opts = inputs["options"]
    sparse = dict(
        inputs["attention"],
        ratio=opts["index_ratio"],
        start=opts["index_start"],
        history=inputs["index"]["history"],
        pool=incoming["pool"],
        table=incoming["table"],
        cache_bindings={},
    )
    for token in range(8):
        for half in range(2):
            for lane in range(5):
                owner = 30 * (token // 2) + 6 * lane + 3 * (token % 2) + half
                sparse["cache_bindings"][token, half, lane] = dict(
                    query=cache.outputs["query"][owner], window=cache.outputs["window"][owner], query_compact=True
                )
    if "selection_fa" in incoming:
        sparse.update(selection_fa=incoming["selection_fa"], online_entry=True)
    elif "selection_sources" in incoming:
        sparse["selection_sources"] = incoming["selection_sources"]
    else:
        sparse["ids"] = incoming["ids"]
    for name in ("pool_binding", "pool_slots", "page_bindings", "page_count"):
        if name in incoming:
            sparse[name] = incoming[name]
    attention = reuse(
        worker,
        sparse,
        device_ids=device_ids,
        workspace_offset=binding.offset("attention", 40 * MIB),
        global_offset=binding.next_global_offset,
    )
    handles = built["c1_reuse_fa"].register(worker, attention)
    config = binding.config_for("c1_reuse_fa")
    binding.complete(
        worker.submit(lambda orch, _args, _config: attention.launch(orch, handles, config)),
        registrations=(handles["fetch"], handles["attention"], *handles["exchange"].values()),
    )
    binding.stages["c1_reuse_fa"] = attention
    binding.next_global_offset = attention.next_global_offset
    output_ffn(
        binding,
        dict(
            inputs,
            front=cache,
            attention=tuple(
                Endpoint(
                    attention.output_addresses[token, half],
                    32768,
                    token // 2,
                    3 * (token % 2) + half,
                    device_ids[token // 2],
                )
                for token in range(8)
                for half in range(2)
            ),
        ),
    )
    binding.outputs["window"] = tuple(cache.outputs["window"][r] for r in sorted(cache.outputs["window"]))
    binding.outputs["provenance"] = incoming.get("provenance", [])
    return binding
