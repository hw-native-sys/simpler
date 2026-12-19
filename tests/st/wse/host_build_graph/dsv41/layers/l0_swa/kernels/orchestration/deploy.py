# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source input_window/output_ffn outline connected through real resident tensors.

Layer plans initialize disjoint frames before submitting native dependencies.
"""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
from simpler.task_interface import CallConfig
from simpler.worker import ExecutionContextRefused

from .....common import host_binding
from .....common.deployment import EXPERT_UP, FA_GROUPS, core_lists, require_die
from .....common.host_binding import resident_dependencies
from .....common.operator_tasks import LayerPipeline
from .....common.tensor_transfer import Endpoint
from .....operators.engram import program as engram
from .....operators.engram.kernels.orchestration import layout as engram_layout
from .....operators.ffn import program as ffn
from .....operators.ffn.kernels.orchestration import combine
from .....operators.ffn.kernels.orchestration.deploy import frame_bytes as ffn_frame_bytes
from .....operators.gate import program as gate
from .....operators.gate.kernels.orchestration.deploy import frame_bytes as gate_frame_bytes
from .....operators.gate.kernels.orchestration.deploy import route_capacity
from .....operators.hc_ffn import program as hc_ffn
from .....operators.hc_ffn.kernels.orchestration import layout as hc_layout
from .....operators.mla_prolog import program as mla_prolog
from .....operators.sparse_attn.kernels.orchestration.deploy import bind_window
from .....operators.sparse_attn.kernels.orchestration.layout import WORKSPACE_BYTES
from .....operators.wo_input import program as wo_input
from .....operators.wo_input.kernels.orchestration import layout as input_layout
from .....operators.wo_projection import program as wo_projection
from .....operators.wo_projection.kernels.orchestration import layout as projection_layout
from ....sources import ENGRAM_LAYERS

MIB = 1024 * 1024
OFFSETS = dict(
    front=0,
    engram=20 * MIB,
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
    stage_placements: dict = field(default_factory=dict)
    stage_offsets: dict = field(default_factory=lambda: dict(OFFSETS))

    plan: list = field(default_factory=list)
    cleanup: object = None
    graph: object = None
    task_ranges: dict = field(default_factory=dict)

    def finish_graph(self):
        graph = self.graph
        self.graph = None
        self.task_ranges = graph.ranges
        submission = graph.register(self, self.worker, graph.kernels)

        def launch(orch, config, *, dependencies):
            return submission.launch(self, orch, config, (*graph.dependencies, *dependencies))

        self.enqueue("layer", launch, (submission.handle,))

    def offset(self, name, default=None):
        value = self.stage_offsets.get(name, default)
        if type(value) is not int or value < 0 or value % 512:
            raise ValueError(f"{name}: stage base must be a nonnegative 512-byte SRAM offset")
        return value

    def config_for(self, name):
        if self.capture_prefix:
            self.config.output_prefix = self.capture_prefix + "-" + name
        return self.config

    def enqueue(self, name, launch, registrations):
        if self.cleanup is None:
            with self.single_run():
                self.enqueue(name, launch, registrations)
            return self.completion
        for handle in registrations:
            self.cleanup.callback(self.worker.unregister, handle)
        stage = host_binding.LayerStage(len(self.plan))
        self.plan.append((stage, name, launch))
        return stage

    def _launch(self, orch, _args, _config):
        ready = ()
        try:
            for stage, name, launch in self.plan:
                result = launch(orch, config=self.config_for(name), dependencies=ready)
                ready = result if isinstance(result, tuple) else (result,)
                stage.tasks = ready
        finally:
            for stage, _, _ in self.plan:
                stage.tasks = ()

    @contextmanager
    def single_run(self, *, native=False):
        """Retain registered callables through submission, cancellation and the final fence."""
        if self.cleanup is not None:
            raise RuntimeError("nested layer run")
        with ExitStack() as cleanup:
            self.cleanup = cleanup
            try:
                if native:
                    self.graph = LayerPipeline(self.device_ids, self.built["front"])
                yield
                if self.graph is not None:
                    self.finish_graph()
                if self.plan:
                    self.complete(self.worker.submit(self._launch))
            finally:
                self.graph = None
                self.plan.clear()
                self.cleanup = None

    def complete(self, run, *, registrations=()):
        self.runs.append(run)
        with ExitStack() as cleanup:
            for handle in registrations:
                cleanup.callback(self.worker.unregister, handle)
            try:
                run.wait(timeout=1200)
            except BaseException as error:
                # An interruption may leave native users live. Retry outside
                # refused contexts only, preserving the original exception.
                try:
                    if not run.finalized and not isinstance(error, ExecutionContextRefused):
                        run.wait()
                except BaseException as retry_error:
                    raise error from retry_error
                finally:
                    if not run.finalized:
                        # Without a terminal fence, leave both sets of
                        # registrations owned by the Worker until teardown.
                        cleanup.pop_all()
                        if self.cleanup is not None:
                            self.cleanup.pop_all()
                raise
        return run

    @property
    def completion(self):
        if self.graph is not None:
            return self.graph.producer
        return self.plan[-1][0] if self.plan else self.runs[-1]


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


def _swa_frames(binding, inputs, child, core):
    # The two head halves occupy columns 0, 1, 3 and 4 of each row.
    if core % 3 != 2:
        yield "swa", binding.offset("swa"), WORKSPACE_BYTES + 32 * 4 + 128 * 4


def _validate_residual(binding, inputs, memories, endpoints, attention_frames):
    """Check the live residual against each reserved frame on its own Core."""
    capacity = route_capacity(inputs["options"]["slot_rows"])
    tail = [
        ("wo_input", binding.offset("wo_input"), input_layout.ARENA),
        ("wo_projection", binding.offset("wo_projection"), projection_layout.ARENA),
        ("hc_ffn", binding.offset("hc_ffn") + hc_layout.ATTENTION, hc_layout.ARENA - hc_layout.ATTENTION),
        ("gate", binding.offset("gate"), gate_frame_bytes(capacity, len(inputs["ep_mx"][0]))),
        ("ffn", binding.offset("ffn"), ffn_frame_bytes(capacity)),
    ]
    if inputs["options"]["layer"] in ENGRAM_LAYERS:
        tail.append(("front", binding.offset("front"), 6 * MIB))
    if inputs.get("publish_layer_output", False):
        tail.append(("combine", binding.offset("combine"), combine.frame_bytes()))
    writes = []
    for endpoint in endpoints:
        if not isinstance(endpoint, Endpoint):
            raise ValueError("Expected a resident BF16 Endpoint")
        child, core = endpoint.child, endpoint.core
        base = memories[child].get_base_addr(coreid=core)
        for name, offset, size in (*attention_frames(binding, inputs, child, core), *tail):
            writes.append((name, Endpoint(base + offset, size, child, core, binding.device_ids[child])))
    host_binding.validate(
        memories, binding.device_ids, live=[(f"residual[{r}]", e) for r, e in enumerate(endpoints)], writes=writes
    )


def input_window(binding, inputs, *, attention_frames=None, window_rms_epsilon=1e-20):
    opts = inputs["options"]
    if opts.get("input_layout", "sharded") != "sharded":
        raise ValueError("hc_qa supports only the sharded input layout on the 120-core runtime")
    layer = opts.get("layer")
    if layer in ENGRAM_LAYERS:
        engram_inputs = inputs.get("engram")
        if engram_inputs is None:
            raise ValueError(f"L{layer} requires Engram inputs")
        operands, qr_gamma = inputs["front"]
        resident = dict(inputs.get("resident") or {})
        x = resident.pop("x", operands[0])
        pre_mix = resident.get("pre_mix", operands[1])
        resident_dependencies(dict(x=x, pre_mix=pre_mix))
        if attention_frames is not None:
            memories = require_die(binding.worker, binding.device_ids)
            bypass = bool(np.asarray(engram_inputs["image_mask"]).all())
            if bypass and isinstance(x, dict):
                endpoints = x["endpoints"]
            else:
                offset = binding.offset("engram") + (engram_layout.ARENA if bypass else engram_layout.Y)
                endpoints = tuple(
                    Endpoint(
                        memories[r % 4].get_base_addr(coreid=r // 4) + offset,
                        4096,
                        r % 4,
                        r // 4,
                        binding.device_ids[r % 4],
                    )
                    for r in range(80)
                )
            _validate_residual(binding, inputs, memories, endpoints, attention_frames)
        shards = pre_mix["endpoints"] if isinstance(pre_mix, dict) else ()
        live = [(f"pre_mix[{rank}]", e) for rank, e in enumerate(shards)]
        stage = engram.deploy(
            binding.worker,
            dict(engram_inputs, x=x),
            device_ids=binding.device_ids,
            arena_offset=binding.offset("engram"),
            global_offset=binding.next_global_offset,
            live=live,
        )
        binding.stages["engram"] = stage
        binding.next_global_offset = stage.next_global_offset
        completion = stage.upstream
        if stage.peers is not None:
            handle = binding.worker.register(binding.built["engram"])
            completion = binding.complete(
                stage.launch(handle, config=binding.config_for("engram")), registrations=(handle,)
            )
        residual = stage.resident_output(completion)
        binding.outputs["engram_y"] = residual["endpoints"]
        inputs = dict(inputs, front=((residual, *operands[1:]), qr_gamma), resident=resident)
    front = mla_prolog.prepare_resident(
        binding.worker,
        inputs,
        built=binding.built["front"],
        graph=binding.graph,
        device_ids=binding.device_ids,
        workspace_offset=binding.offset("front"),
        global_offset=binding.next_global_offset,
        rms_epsilon=1e-20,
        window_rms_epsilon=window_rms_epsilon,
    )
    try:
        if (
            layer not in ENGRAM_LAYERS
            and attention_frames is not None
            and (inputs.get("resident") or isinstance(inputs["front"][0][0], dict))
        ):
            memories = require_die(binding.worker, binding.device_ids)
            _validate_residual(binding, inputs, memories, tuple(front.outputs["x"].values()), attention_frames)
    except BaseException:
        if front.submission is not None:
            binding.worker.unregister(front.submission.handle)
        raise
    if front.submission is not None:
        binding.enqueue("front", front.launch, (front.submission.handle,))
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
        placement=binding.stage_placements.get(name),
        global_offset=binding.next_global_offset,
        build_dir=binding.build_dir / name,
        pto_isa_root=binding.pto_isa_root,
    )
    binding.stages[name] = stage
    binding.next_global_offset = stage.next_global_offset
    if binding.graph is not None:
        binding.graph.append(name, *stage.native_tasks(binding.built[name]), fence=name == "wo_input")
        return stage.resident_outputs(binding.completion)
    submission = stage.register(binding.worker, binding.built[name])
    binding.enqueue(name, partial(stage.launch_into, submission=submission), (submission.handle,))
    return stage.resident_outputs(binding.completion)


def output_ffn(binding, inputs, *, observe_dispatch=False):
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
            residual=_resident((front.outputs["x"][r] for r in range(80)), binding.completion),
            attention=projected["attention_out"],
            coeff=_resident((front.outputs["coefficients"][r] for r in range(80)), binding.completion),
            native_root=opts["native_root"],
        ),
    )
    routed = gate.prepare(
        binding.worker,
        dict(weights=inputs["gate"][0], bias=inputs["gate"][1], external_mx=inputs["ep_mx"], options=opts),
        sram_offset=binding.offset("gate"),
        placement=binding.stage_placements.get("gate"),
        global_offset=binding.next_global_offset,
        device_ids=binding.device_ids,
        resident=dict(xffn=mixed["xffn"]["endpoints"]),
    )
    binding.stages["gate"] = routed
    binding.next_global_offset = routed.next_global_offset
    if binding.graph is not None:
        binding.graph.append("gate", *routed.native_tasks(binding.built["gate"]))
    else:
        handles = routed.register(binding.worker, binding.built["gate"])
        binding.enqueue("gate", partial(routed.launch, submission=handles), (handles.handle,))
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
        placement=binding.stage_placements.get("ffn"),
        global_offset=binding.next_global_offset,
        device_ids=binding.device_ids,
        resident=routed.resident_outputs(),
    )
    binding.stages["ffn"] = outputs
    binding.next_global_offset = outputs.next_global_offset
    if binding.graph is not None:
        binding.graph.append("ffn", *outputs.native_tasks(binding.built["ffn"]))
    else:
        handles = outputs.register(binding.worker, binding.built["ffn"])
        binding.enqueue("ffn", partial(outputs.launch, submission=handles), (handles.handle,))
    binding.outputs.update(outputs.resident_outputs())
    if publish_layer_output:
        if binding.graph is not None:
            binding.finish_graph()
        combined = ffn.prepare_combine(
            binding.worker,
            outputs.combine_inputs(),
            routed.resident_outputs(),
            {name: value["endpoints"] for name, value in mixed.items()},
            inputs["remote_expert_outputs"],
            sram_offset=binding.offset("combine"),
            global_offset=binding.next_global_offset,
            device_ids=binding.device_ids,
        )
        binding.stages["combine"] = combined
        binding.next_global_offset = combined.next_global_offset
        handles = combined.register(binding.worker, binding.built["combine"])
        binding.enqueue(
            "combine",
            partial(combined.launch, handles=handles),
            tuple(handle for group in handles.values() for handle in group.values()),
        )
        binding.outputs.update(combined.outputs)
    views = routed.resident_outputs()
    binding.outputs.update(
        selected=tuple(endpoint.slice(0, 24) for endpoint in views["selection"]),
        weights=tuple(endpoint.slice(24, 24) for endpoint in views["selection"]),
    )
    for slot, members in enumerate(EXPERT_UP):
        binding.outputs[f"slot{slot}_count"] = tuple(views["slot_count"][rank] for rank in members)
        if observe_dispatch:
            for field in ("expert_input_q", "expert_input_s"):
                binding.outputs[f"slot{slot}_{field}"] = tuple(views[field][rank] for rank in members)
        if slot == 3:
            continue
        root = members[0]
        binding.outputs[f"slot{slot}_map"] = (views["slot_map"][root],)
        for row in range(routed.capacity):
            pair = views["route_pair"][root].slice(8 * row, 8)
            binding.outputs[f"slot{slot}_index_{row}"] = (pair.slice(0, 4),)
            binding.outputs[f"slot{slot}_weight_{row}"] = (pair.slice(4, 4),)
    return binding.outputs


def validate_stage_placements(stage_placements):
    """Normalize per-child output layouts before any operator writes SRAM."""
    counts = {"wo_input": 30, "wo_projection": 20, "hc_ffn": 20, "gate": 30, "ffn": 30}
    rows = {}
    if stage_placements is None:
        return rows
    if not isinstance(stage_placements, dict):
        raise ValueError("stage_placements must be a dictionary")
    for name, placement in stage_placements.items():
        if name not in counts:
            raise ValueError(f"unsupported output stage placement: {name}")
        if placement is None:
            raise ValueError(f"{name} requires explicit placement rows")
        rows[name] = core_lists(placement, counts[name])
    return rows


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
    stage_placements=None,
):
    """Build host metadata. The first operator validates device windows after its resident inputs complete."""
    config = config or CallConfig()
    offsets = dict(OFFSETS, **({} if stage_offsets is None else stage_offsets))
    if any(type(value) is not int or value < 0 or value % 512 for value in offsets.values()):
        raise ValueError("stage bases must be nonnegative 512-byte SRAM offsets")
    rows = validate_stage_placements(stage_placements)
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
        stage_placements=rows,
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
    stage_placements=None,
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
        stage_placements=stage_placements,
    )
    cache = input_window(binding, inputs, attention_frames=_swa_frames)
    slots, sink = inputs["sliding"]
    linked = {}
    for token in range(8):
        for half in range(2):
            for lane in range(5):
                owner = FA_GROUPS[2 * token + half][lane]
                linked[token, half, lane] = dict(
                    query=cache.outputs["query"][owner], window=cache.outputs["window"][owner], query_compact=True
                )
    attention = bind_window(
        worker,
        dict(cache_bindings=linked, visible=slots, sink=sink),
        device_ids=device_ids,
        workspace_offset=binding.offset("swa"),
        chained=True,
    )
    binding.stages["swa"] = attention
    handle = worker.register(built["swa"])
    config = binding.config_for("swa")
    binding.complete(
        worker.submit(lambda orch, _args, _config: attention.launch(orch, handle, config)), registrations=(handle,)
    )
    output_ffn(binding, dict(inputs, front=cache, attention=attention.output_endpoints))
    binding.outputs["window"] = tuple(cache.outputs["window"][owner] for owner in sorted(cache.outputs["window"]))
    return binding
