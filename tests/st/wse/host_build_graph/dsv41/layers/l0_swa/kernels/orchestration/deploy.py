# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source input_window/output_ffn outline connected through real resident tensors.

The caller owns Worker setup. Each whole-run fence completes before the next
operator queries child memory or initializes a disjoint private SRAM frame.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from simpler.task_interface import CallConfig

from .....common.deployment import EXPERT_UP, require_die
from .....common.tensor_transfer import Endpoint
from .....operators.ffn import program as ffn
from .....operators.gate import program as gate
from .....operators.hc_ffn import program as hc_ffn
from .....operators.mla_prolog import program as mla_prolog
from .....operators.swa.kernels.orchestration.deploy import bind_resident as swa
from .....operators.wo_input import program as wo_input
from .....operators.wo_projection import program as wo_projection

MIB = 1024 * 1024
OFFSETS = dict(
    front=0,
    swa=8 * MIB,
    wo_input=12 * MIB,
    wo_projection=14 * MIB,
    hc_ffn=16 * MIB,
    gate=18 * MIB,
    ffn=24 * MIB,
    combine=28 * MIB,
)


@dataclass
class Binding:
    worker: object
    device_ids: tuple
    config: object
    built: dict
    build_dir: Path
    pto_isa_root: object
    next_global_offset: int
    stages: dict = field(default_factory=dict)
    runs: list = field(default_factory=list)
    outputs: dict = field(default_factory=dict)
    capture_prefix: str = ""
    stage_offsets: dict = field(default_factory=lambda: dict(OFFSETS))

    def offset(self, name, default=None):
        value = self.stage_offsets.get(name, default)
        if type(value) is not int or value < 0 or value % 512:
            raise ValueError(f"{name}: stage base must be a nonnegative 512-byte SRAM offset")
        return value

    def config_for(self, name):
        if self.capture_prefix:
            self.config.output_prefix = self.capture_prefix + "-" + name
        return self.config

    def complete(self, run, *, registrations=()):
        self.runs.append(run)
        run.wait(timeout=1200)
        for handle in registrations:
            self.worker.unregister(handle)
        return run

    @property
    def completion(self):
        return self.runs[-1]


def wo_weights(root):
    root = Path(root)
    return dict(
        wa=np.memmap(root / "D99/w_nz.bin", mode="r", dtype="u1", shape=(8, 32, 4096, 32)),
        sa=np.memmap(root / "D99/w_scale.bin", mode="r", dtype="u1", shape=(8, 64, 1024, 2)),
        wb=np.memmap(root / "D102/w_nz.bin", mode="r", dtype="u1", shape=(160, 8192, 32)),
        sb=np.memmap(root / "D102/w_scale.bin", mode="r", dtype="u1", shape=(128, 5120, 2)),
    )


def index_projection(inputs):
    opts = inputs["options"]
    _, _, ww, wk, wg, gamma, state, cs = inputs["index"]["operands"]
    return dict(
        ww=ww,
        wk=wk,
        wg=wg,
        gamma=gamma,
        state=state,
        cs=cs,
        qweights=inputs["index"]["qweights"],
        start=opts["index_start"],
    )


def input_window(binding, inputs):
    opts = inputs["options"]
    if opts.get("input_layout", "sharded") != "sharded":
        raise ValueError("hc_qa supports only the sharded input layout on the 120-core runtime")
    front = mla_prolog.prepare_resident(
        binding.worker,
        inputs,
        built=binding.built["front"],
        device_ids=binding.device_ids,
        workspace_offset=binding.offset("front"),
        global_offset=binding.next_global_offset,
        rms_epsilon=1e-20,
    )
    handles = mla_prolog.register(binding.worker, binding.built["front"])
    binding.complete(
        mla_prolog.launch(binding.worker, handles, front, binding.config_for("front")),
        registrations=(
            handles["hc_qa"],
            handles["qa_norm"],
            *handles["window_qkv"].values(),
            handles["window_cache"],
            *front.transfer_handles.values(),
            *front.gather_handles.values(),
            *front.front.owned_transfer_handles,
        ),
    )
    binding.stages["front"] = front
    binding.next_global_offset = front.next_global_offset
    return front


def _resident(endpoints, completion):
    return dict(endpoints=tuple(endpoints), completion=completion)


def _prepare(binding, module, name, inputs):
    stage = module.prepare(
        binding.worker,
        inputs,
        device_ids=binding.device_ids,
        arena_offset=binding.offset(name),
        global_offset=binding.next_global_offset,
        build_dir=binding.build_dir / name,
        pto_isa_root=binding.pto_isa_root,
    )
    binding.stages[name] = stage
    binding.next_global_offset = stage.next_global_offset
    handle = binding.built[name].register(binding.worker)
    binding.complete(stage.launch(handle, config=binding.config_for(name)), registrations=(handle,))
    return stage.resident_outputs(binding.completion)


def output_ffn(binding, inputs):
    opts, front = inputs["options"], inputs["front"]
    encoded = _prepare(
        binding,
        wo_input,
        "wo_input",
        dict(
            attention=_resident(inputs["attention"], binding.completion),
            rotation=_resident((front.outputs["rotation"][r] for r in range(64)), binding.completion),
        ),
    )
    projected = _prepare(binding, wo_projection, "wo_projection", dict(encoded, **wo_weights(opts["capture_root"])))
    mixed = _prepare(
        binding,
        hc_ffn,
        "hc_ffn",
        dict(
            x=_resident((front.outputs["x"][r] for r in range(80)), binding.completion),
            attention_out=projected["attention_out"],
            coefficients=_resident((front.outputs["coefficients"][r] for r in range(80)), binding.completion),
            native_root=opts["native_root"],
        ),
    )
    routed = gate.prepare(
        binding.worker,
        dict(weights=inputs["gate"][0], bias=inputs["gate"][1], external_mx=inputs["ep_mx"], options=opts),
        sram_offset=binding.offset("gate"),
        global_offset=binding.next_global_offset,
        device_ids=binding.device_ids,
        resident=dict(xffn=mixed["xffn"]["endpoints"]),
    )
    binding.stages["gate"] = routed
    binding.next_global_offset = routed.next_global_offset
    handles = routed.register(binding.worker, binding.built["gate"])
    config = binding.config_for("gate")
    binding.complete(
        binding.worker.submit(lambda orch, _args, _config: routed.launch(orch, handles, config)),
        registrations=tuple(handle for group in handles.values() for handle in group.values()),
    )
    publish_layer_output = inputs.get("publish_layer_output", False)
    outputs = ffn.prepare(
        binding.worker,
        dict(
            capacity=routed.capacity,
            options=dict(seed=opts.get("expert_seed", 41112)),
            expert_weights=inputs["expert_weights"],
            keep_down_shards=publish_layer_output,
        ),
        sram_offset=binding.offset("ffn"),
        global_offset=binding.next_global_offset,
        device_ids=binding.device_ids,
        resident=routed.resident_outputs(),
    )
    binding.stages["ffn"] = outputs
    binding.next_global_offset = outputs.next_global_offset
    handles = outputs.register(binding.worker, binding.built["ffn"])
    config = binding.config_for("ffn")
    binding.complete(
        binding.worker.submit(lambda orch, _args, _config: outputs.launch(orch, handles, config)),
        registrations=tuple(handle for group in handles.values() for handle in group.values()),
    )
    binding.outputs.update(outputs.resident_outputs())
    if publish_layer_output:
        combined = ffn.prepare_combine(
            binding.worker,
            outputs.resident_outputs(),
            routed.resident_outputs(),
            {name: value["endpoints"] for name, value in mixed.items()},
            routed.capacity,
            inputs["remote_expert_outputs"],
            sram_offset=binding.offset("combine"),
            global_offset=binding.next_global_offset,
            device_ids=binding.device_ids,
        )
        binding.stages["combine"] = combined
        binding.next_global_offset = combined.next_global_offset
        handles = combined.register(binding.worker, binding.built["combine"])
        config = binding.config_for("combine")
        binding.complete(
            binding.worker.submit(lambda orch, _args, _config: combined.launch(orch, handles, config)),
            registrations=tuple(handle for group in handles.values() for handle in group.values()),
        )
        binding.outputs.update(combined.outputs)
    views = routed.resident_outputs()
    binding.outputs.update(
        selected=tuple(endpoint.slice(0, 24) for endpoint in views["selection"]),
        weights=tuple(endpoint.slice(24, 24) for endpoint in views["selection"]),
    )
    for slot, members in enumerate(EXPERT_UP):
        binding.outputs[f"slot{slot}_count"] = tuple(views["slot_count"][rank] for rank in members)
        if slot == 3:
            continue
        root = members[0]
        binding.outputs[f"slot{slot}_map"] = (views["slot_map"][root],)
        for row in range(routed.capacity):
            pair = views["route_pair"][root].slice(8 * row, 8)
            binding.outputs[f"slot{slot}_index_{row}"] = (pair.slice(0, 4),)
            binding.outputs[f"slot{slot}_weight_{row}"] = (pair.slice(4, 4),)
    return binding.outputs


def create_binding(
    worker,
    *,
    built,
    build_dir,
    device_ids=(0, 1, 2, 3),
    global_offset=160 * MIB,
    config=None,
    pto_isa_root=None,
    stage_offsets=None,
):
    require_die(worker, device_ids)
    config = config or CallConfig()
    offsets = dict(OFFSETS, **({} if stage_offsets is None else stage_offsets))
    if any(type(value) is not int or value < 0 or value % 512 for value in offsets.values()):
        raise ValueError("stage bases must be nonnegative 512-byte SRAM offsets")
    return Binding(
        worker,
        tuple(device_ids),
        config,
        built,
        Path(build_dir),
        pto_isa_root,
        global_offset,
        capture_prefix=config.output_prefix,
        stage_offsets=offsets,
    )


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
    stage_offsets=None,
):
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    if inputs.get("publish_layer_output", False) and "combine" not in built:
        raise ValueError("published layer output requires build(publish_layer_output=True)")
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
    cache = input_window(binding, inputs)
    slots, sink = inputs["sliding"]
    linked = {}
    for token in range(8):
        for half in range(2):
            for lane in range(5):
                owner = 30 * (token // 2) + 6 * lane + 3 * (token % 2) + half
                linked[token, half, lane] = dict(
                    query=cache.outputs["query"][owner], window=cache.outputs["window"][owner], query_compact=True
                )
    attention = swa(
        worker,
        dict(cache_bindings=linked, visible=slots, sink=sink),
        device_ids=device_ids,
        workspace_offset=binding.offset("swa"),
    )
    binding.stages["swa"] = attention
    handle = worker.register(built["swa"])
    config = binding.config_for("swa")
    binding.complete(
        worker.submit(lambda orch, _args, _config: attention.launch(orch, handle, config)), registrations=(handle,)
    )
    attention_outputs = []
    for token in range(8):
        for half in range(2):
            child = token // 2
            core = 3 * (token % 2) + half
            attention_outputs.append(
                Endpoint(attention.output_addresses[token, half], 32768, child, core, device_ids[child])
            )
    output_ffn(binding, dict(inputs, front=cache, attention=tuple(attention_outputs)))
    binding.outputs["window"] = tuple(cache.outputs["window"][owner] for owner in sorted(cache.outputs["window"]))
    return binding
