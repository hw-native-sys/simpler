# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native public compilation and registration interface."""

import struct
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TaskHandle, TensorArgType
from simpler.worker import RunHandle
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication import indexer_exchange
from ...common.communication.tensor_transfer import Endpoint
from ..qa_norm import program as qa_norm

# ── Program Build ─────────────────────


def build_core(platform="wsesim", *, build_dir, pto_isa_root=None, fused_q=False, compiled=None):
    class Compiler(KernelCompiler):
        def _sim_incore_compile_flags(self, core_type):
            return [
                *super()._sim_incore_compile_flags(core_type),
                "-ffp-contract=off",
                *(["-DDSV41_C2_FUSED_Q"] if fused_q else []),
            ]

    compiler = Compiler(platform)
    root = Path(__file__).parent / "kernels"
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    core = CoreCallable.build(
        signature=[D.INOUT, D.IN, D.IN, D.IN, D.IN] + [D.SCALAR] * 13,
        binary=compiler.compile_incore(
            str(root / "incore/t130_indexer_q.cpp"),
            core_type="",
            build_dir=str(build_dir),
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    if compiled is not None:
        compiled[130, fused_q] = core
    return core


def build(binding, platform="wsesim", *, build_dir, pto_isa_root=None):
    root = Path(build_dir)
    root.mkdir(parents=True, exist_ok=True)
    exchange = indexer_exchange.build_core(platform, build_dir=root / "exchange", pto_isa_root=pto_isa_root)
    children = [(i, exchange) for i in sorted({x.kernel for x in (binding.producer, *binding.transfers) if x})]
    if binding.qa is not None:
        children.extend(qa_norm.children(platform, build_dir=root / "qa", pto_isa_root=pto_isa_root))
    if binding.inputs["mode"]:
        children.append(
            (binding.inputs.get("kernel_id", 0), build_core(platform, build_dir=root / "q", pto_isa_root=pto_isa_root))
        )

    binary = KernelCompiler(platform).compile_orchestration(
        "host_build_graph", str(Path(__file__).parent / "kernels/orchestration/orchestration.cpp"), build_dir=root
    )
    args = binding.args
    directions = {TensorArgType.INPUT: D.IN, TensorArgType.INOUT: D.INOUT, TensorArgType.OUTPUT_EXISTING: D.OUT}
    return ChipCallable.build(
        platform=platform,
        signature=[directions[args.tag(i)] for i in range(args.tensor_count())] + [D.SCALAR] * args.scalar_count(),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=children,
    )


# ── Resource Planning ─────────────────

CORES, RETICLES, ROWS, COLUMNS = 120, 4, 5, 6
LI_GROUPS = tuple(tuple(30 * (t // 2) + 3 * (t % 2) + s // 5 + 6 * (s % 5) for s in range(15)) for t in range(8))


def index_panels(qweights, query_cores):
    """Split each MXFP8 head between two QR ranks in region-interleaved order."""

    if len(qweights) != 32 or len(query_cores) != 4 or any(len(row) != 16 for row in query_cores):
        raise ValueError("Expected 32 heads and 64 QR receivers")
    panels = {}
    for rank in range(64):
        region = rank % 4
        column = query_cores[region][rank // 4]
        core = 36 * region + column
        if not 0 <= column < 20 or core in panels:
            raise ValueError("Invalid QR rank placement")
        codes, scales = map(np.asarray, qweights[rank // 2])
        if (
            codes.shape != (128, 1280)
            or scales.shape != (128, 40)
            or codes.dtype != np.uint8
            or scales.dtype != np.uint8
        ):
            raise ValueError("Expected MXFP8 index projection")
        start = 64 * (rank % 2)
        panels[core] = codes[start : start + 64].tobytes() + scales[start : start + 64].tobytes()
    return panels


VERSION = 1
SUM_MEMBERS = (8, 32, 36, 80)


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple
    dtype: str
    strides: tuple
    group: int = 0


@dataclass(frozen=True)
class Task:
    core: int
    rows: tuple
    channels: tuple
    k: tuple = (0, 0)


@dataclass(frozen=True)
class Segment:
    """Source core and equal-layout local-buffer byte offsets; receiver owns dst."""

    source: int
    receiver: int
    source_offset: int
    destination_offset: int
    count: int


@dataclass(frozen=True)
class ExchangePlan:
    name: str
    members: tuple
    source_bytes: int
    destination_bytes: int
    segments: tuple
    scope: str
    epoch: int

    def validate(self):
        members = set(self.members)
        if not members or len(members) != len(self.members):
            raise ValueError(self.name + ": distinct ordered members required")
        if any(type(c) is not int or not 0 <= c < CORES for c in self.members):
            raise ValueError(self.name + ": invalid physical core")
        written = {}
        for s in self.segments:
            if s.source not in members or s.receiver not in members:
                raise ValueError(self.name + ": source/receiver outside group")
            if min(s.source_offset, s.destination_offset, s.count) < 0:
                raise ValueError(self.name + ": negative byte range")
            if s.source_offset + s.count > self.source_bytes or s.destination_offset + s.count > self.destination_bytes:
                raise ValueError(self.name + ": buffer overrun")
            if not s.count:
                continue  # empty task remains in the synchronization membership
            span = (s.destination_offset, s.destination_offset + s.count)
            written.setdefault(s.receiver, []).append(span)
        for spans in written.values():
            spans.sort()
            if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
                raise ValueError(self.name + ": overlapping destination ownership")
        return self


@dataclass(frozen=True)
class ReductionPlan:
    members: tuple
    rows: int
    cols: int
    owner: int
    dtype: str = "fp32"
    order: str = "rank_ascending"

    def validate(self, launch=False):
        if any(type(member) is not int or not 0 <= member < CORES for member in self.members) or (
            type(self.owner) is not int or not 0 <= self.owner < CORES
        ):
            raise ValueError("invalid physical core")
        if (
            len(set(self.members)) != len(self.members)
            or self.owner not in self.members
            or self.dtype != "fp32"
            or self.order != "rank_ascending"
            or self.rows < 1
            or self.cols % 32
        ):
            raise ValueError("invalid FP32 reduction contract")
        if launch and len(self.members) not in SUM_MEMBERS:
            raise ValueError(f"SUM with {len(self.members)} members unsupported; this frontend qualifies {SUM_MEMBERS}")
        return self


def _partition(total, count, unit=1):
    if total % unit or count < 1:
        raise ValueError("invalid partition")
    return tuple((total // unit * i // count * unit, total // unit * (i + 1) // count * unit) for i in range(count))


def _cover(tasks, rows, channels, stage, unit):
    # Byte-sized fixtures and the production shapes fit comfortably in this map.
    coverage = bytearray(rows * channels)
    for t in tasks:
        if type(t.core) is not int or not 0 <= t.core < CORES:
            raise ValueError(stage + ": invalid core")
        rb, re = t.rows
        cb, ce = t.channels
        if not 0 <= rb <= re <= rows or not 0 <= cb <= ce <= channels or cb % unit or ce % unit:
            raise ValueError(stage + ": invalid range/alignment")
        for r in range(rb, re):
            for c in range(cb, ce):
                at = r * channels + c
                if coverage[at]:
                    raise ValueError(stage + ": duplicate output ownership")
                coverage[at] = 1
    if not all(coverage):
        raise ValueError(stage + ": missing input/output slice")


@dataclass(frozen=True)
class FrontendPlan:
    query_count: int
    qr_width: int
    heads: int
    qr_tasks: tuple
    qb_tasks: tuple
    k_token_owners: tuple
    wk_tasks: tuple
    weights_tasks: tuple
    weights_owner: int
    li_receivers: tuple
    epoch: int = 1
    request: int = 0
    layer: int = 0
    version: int = VERSION
    q_scope: str = "per_query"
    hadamard_contract: str = "explicit_bf16_matrix_and_fp32_normalization"
    q_boundary: str = "fp32_projection_rope_then_bf16"
    k_boundary: str = "fp32_sum_to_bf16_then_approved_rmsnorm"
    quant_modes: tuple = ("standalone", "mega")
    cache_state: str = "caller_owned_uncommitted"
    schedule: tuple = (
        "qr_quant",
        "qr_exchange",
        "qb_rope",
        "q_allgather",
        "q_hadamard_quant",
        "k_alltoall",
        "wk",
        "wk_sum",
        "k_postprocess",
        "weights_projection",
        "weights_sum",
        "weights_postprocess",
        "weights_delivery",
        "li",
    )

    @property
    def q_width(self):
        return self.heads * 128

    @property
    def tensors(self):
        q, k, n = self.query_count, self.qr_width, self.q_width
        return dict(
            qr=TensorSpec((q, k), "bf16", (k, 1), 32),
            qr_payload=TensorSpec((q, k), "fp8_e4m3", (k, 1), 32),
            qr_scale=TensorSpec((q, k // 32), "fp8_e8m0", (k // 32, 1), 32),
            q_rope=TensorSpec((q, n), "bf16", (n, 1)),
            q_records=TensorSpec((q, self.heads, 68), "u8", (self.heads * 68, 68, 1), 32),
            k_latent=TensorSpec((q, 512), "bf16", (512, 1)),
            weights_input=TensorSpec((q, 5120), "bf16", (5120, 1)),
            head_weights=TensorSpec((q, 32), "bf16", (32, 1)),
        )

    def validate(self):
        if (
            self.version != VERSION
            or not 1 <= self.query_count <= 8
            or self.qr_width not in (128, 1280)
            or not 1 <= self.heads <= 32
            or self.q_scope != "per_query"
            or self.epoch < 1
            or self.cache_state != "caller_owned_uncommitted"
            or self.hadamard_contract != "explicit_bf16_matrix_and_fp32_normalization"
            or self.q_boundary != "fp32_projection_rope_then_bf16"
            or self.k_boundary != "fp32_sum_to_bf16_then_approved_rmsnorm"
            or self.quant_modes != ("standalone", "mega")
            or type(self.request) is not int
            or self.request < 0
            or type(self.layer) is not int
            or self.layer < 0
        ):
            raise ValueError("unsupported frontend profile/contract")
        phases = (
            "qr_quant",
            "qr_exchange",
            "qb_rope",
            "q_allgather",
            "q_hadamard_quant",
            "k_alltoall",
            "wk",
            "wk_sum",
            "k_postprocess",
            "weights_projection",
            "weights_sum",
            "weights_postprocess",
            "weights_delivery",
            "li",
        )
        if self.schedule != phases:
            raise ValueError("only the declared sequential phase schedule is implemented")
        _cover(self.qr_tasks, self.query_count, self.qr_width, "qr_quant", 32)
        _cover(self.qb_tasks, self.query_count, self.q_width, "qb_rope", 64)
        if any(t.k != (0, self.qr_width) for t in self.qb_tasks):
            raise ValueError("Q_b uses complete K; split-K is not this profile")
        if len(self.li_receivers) != self.query_count or any(not x or len(set(x)) != len(x) for x in self.li_receivers):
            raise ValueError("distinct nonempty per-query LI receiver lists required")
        if any(type(c) is not int or not 0 <= c < CORES for row in self.li_receivers for c in row):
            raise ValueError("invalid LI receiver core")
        if len(self.k_token_owners) != self.query_count or any(
            type(c) is not int or not 0 <= c < CORES for c in self.k_token_owners
        ):
            raise ValueError("one explicit K token owner per row required")
        # K and weights projection tasks cover K, not M/N. Output overlap is the declared SUM.
        for tasks, width, label in ((self.wk_tasks, 512, "wk"), (self.weights_tasks, 5120, "weights")):
            seen = bytearray(width)
            if len(set(t.core for t in tasks)) != len(tasks):
                raise ValueError(label + ": one partial per core required")
            for t in tasks:
                b, e = t.k
                expected_channels = (0, 128) if label == "wk" else (0, 32)
                if (
                    type(t.core) is not int
                    or not 0 <= t.core < CORES
                    or t.rows != (0, self.query_count)
                    or t.channels != expected_channels
                    or not 0 <= b <= e <= width
                    or b % 64
                    or e % 64
                    or e - b not in (0, 64, 128)
                ):
                    raise ValueError(label + ": unsupported split-K task")
                for c in range(b, e):
                    if seen[c]:
                        raise ValueError(label + ": overlapping K slices")
                    seen[c] = 1
            if not all(seen):
                raise ValueError(label + ": missing K slice")
        self.weights_reduction.validate()
        for exchange in self.exchanges():
            exchange.validate()
        return self

    @property
    def weights_reduction(self):
        return ReductionPlan(
            tuple(t.core for t in self.weights_tasks if t.k[1] > t.k[0]), self.query_count, 32, self.weights_owner
        )

    @property
    def wk_reduction(self):
        members = tuple(t.core for t in self.wk_tasks if t.k[1] > t.k[0])
        return ReductionPlan(members, self.query_count, 128, members[0])

    def exchanges(self):
        q, k, n = self.query_count, self.qr_width, self.q_width
        qr_consumers = tuple(dict.fromkeys(t.core for t in self.qb_tasks))
        li = tuple(dict.fromkeys(c for group in self.li_receivers for c in group))

        def exchange(name, segments, src, dst, scope, participants=()):
            members = tuple(
                dict.fromkeys(list(participants) + [s.source for s in segments] + [s.receiver for s in segments])
            )
            return ExchangePlan(name, members, src, dst, tuple(segments), scope, self.epoch)

        qr = []
        for t in self.qr_tasks:
            for r in range(*t.rows):
                b, e = t.channels
                for core in qr_consumers:
                    qr.append(Segment(t.core, core, r * k + b, r * k + b, e - b))
                    # Payload followed by scale, not token-interleaved records.
                    off = q * k + r * (k // 32) + b // 32
                    qr.append(Segment(t.core, core, off, off, (e - b) // 32))
        qrope = []
        for t in self.qb_tasks:
            for r in range(*t.rows):
                b, e = t.channels
                off = (r * n + b) * 2
                qrope.extend(Segment(t.core, core, off, off, (e - b) * 2) for core in self.li_receivers[r])
        latent = []
        for t in self.wk_tasks:
            b, e = t.k
            for r, owner in enumerate(self.k_token_owners):
                latent.append(Segment(owner, t.core, (r * 512 + b) * 2, r * (e - b) * 2, (e - b) * 2))
        weight_bytes = self.tensors["head_weights"].shape[1] * 2
        weights = [
            Segment(self.weights_owner, core, r * weight_bytes, r * weight_bytes, weight_bytes)
            for r, group in enumerate(self.li_receivers)
            for core in group
        ]
        return (
            exchange(
                "qr_delivery",
                qr,
                q * k + q * k // 32,
                q * k + q * k // 32,
                "all_qr",
                tuple(t.core for t in self.qr_tasks) + qr_consumers,
            ),
            exchange(
                "q_allgather", qrope, q * n * 2, q * n * 2, "per_query", tuple(t.core for t in self.qb_tasks) + li
            ),
            exchange(
                "k_alltoall",
                latent,
                q * 512 * 2,
                q * 128 * 2,
                "split_k",
                self.k_token_owners + tuple(t.core for t in self.wk_tasks),
            ),
            exchange("weights_delivery", weights, q * weight_bytes, q * weight_bytes, "per_query"),
        )

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, raw):
        data = dict(raw)
        for field in ("qr_tasks", "qb_tasks", "wk_tasks", "weights_tasks"):
            data[field] = tuple(
                Task(t["core"], tuple(t["rows"]), tuple(t["channels"]), tuple(t["k"])) for t in data[field]
            )
        for field in ("li_receivers",):
            data[field] = tuple(tuple(x) for x in data[field])
        for field in ("k_token_owners", "quant_modes", "schedule"):
            data[field] = tuple(data[field])
        return cls(**data).validate()


def default_plan(  # noqa: PLR0913
    query_count=8,
    qr_width=1280,
    heads=32,
    qr_cores=None,
    qb_cores=None,
    wk_cores=None,
    weights_cores=None,
    k_token_owners=None,
    li_receivers=None,
    weights_owner=None,
    epoch=1,
):
    qr_cores = tuple(range(qr_width // 32)) if qr_cores is None else tuple(qr_cores)
    qb_cores = tuple(range(heads * 2)) if qb_cores is None else tuple(qb_cores)
    wk_cores = tuple(range(8)) if wk_cores is None else tuple(wk_cores)
    weights_cores = tuple(range(80)) if weights_cores is None else tuple(weights_cores)
    k_token_owners = tuple(range(query_count)) if k_token_owners is None else tuple(k_token_owners)
    if li_receivers is None:
        if query_count != len(LI_GROUPS):
            raise ValueError("explicit li_receivers are required unless the plan has eight query rows")
        li_receivers = LI_GROUPS
    else:
        li_receivers = tuple(tuple(x) for x in li_receivers)
    return FrontendPlan(
        query_count,
        qr_width,
        heads,
        tuple(Task(c, (0, query_count), span) for c, span in zip(qr_cores, _partition(qr_width, len(qr_cores), 32))),
        tuple(
            Task(c, (0, query_count), span, (0, qr_width))
            for c, span in zip(qb_cores, _partition(heads * 128, len(qb_cores), 64))
        ),
        k_token_owners,
        tuple(
            Task(c, (0, query_count), (0, 128), span) for c, span in zip(wk_cores, _partition(512, len(wk_cores), 64))
        ),
        tuple(
            Task(c, (0, query_count), (0, 32), span)
            for c, span in zip(weights_cores, _partition(5120, len(weights_cores), 64))
        ),
        weights_cores[0] if weights_owner is None else weights_owner,
        li_receivers,
        epoch,
    ).validate()


def make_q_inputs(case, spec=None):
    if case not in ("routes_small", "routes_default", "q_small"):
        raise ValueError("unknown frontend case " + case)
    spec = {} if spec is None else spec
    if set(spec) - {"plan", "seed", "quant_mode"}:
        raise ValueError("unknown frontend input field")
    if "plan" in spec:
        plan = FrontendPlan.from_dict(spec["plan"])
    elif case == "routes_default":
        plan = default_plan()
    else:
        plan = default_plan(
            query_count=2,
            qr_width=128,
            heads=1,
            qr_cores=(3, 1, 6),
            qb_cores=(5, 2),
            k_token_owners=(6, 1),
            wk_cores=(6, 2, 4, 0),
            li_receivers=((0, 7), (4, 3)),
            weights_owner=5,
        )
    quant_mode = spec.get("quant_mode", 0)
    if quant_mode not in (0, 1):
        raise ValueError("quant_mode must be 0 or 1")
    seed = spec.get("seed", 20261125)
    if type(seed) is not int or seed < 0:
        raise ValueError("invalid seed")
    return dict(
        plan=plan,
        mode=int(case.startswith("q_")),
        quant_mode=quant_mode,
        seed=seed,
        input_spec=dict(plan=plan.to_dict(), seed=seed, quant_mode=quant_mode),
    )


def resident_roles(plan):
    """Q arithmetic and four exchanges. Weights projection cores stay on their own executable."""
    return (
        *(task.core for tasks in (plan.qr_tasks, plan.qb_tasks, plan.wk_tasks) for task in tasks),
        plan.weights_owner,
        *plan.k_token_owners,
        *(core for group in plan.li_receivers for core in group),
    )


def q_core_count(inputs):
    return 1 + max(resident_roles(inputs["plan"]))


# ── Request Preparation ───────────────


def prepare(worker, inputs, *, device_ids=None, placement=None, producer=(), qa_inputs=None, token_count=8):
    source = inputs.get("qr_source")
    if source is not None:
        wait_for_source(source)
    devices = (worker._config.get("device_id", 0),)
    if device_ids is not None and tuple(device_ids) != devices:
        raise ValueError("Invalid Q Device")
    _require_idle(worker)
    with SramBinding(worker) as batch:
        qa = None
        if qa_inputs is not None:
            if source is not None or producer or inputs["plan"].query_count != token_count:
                raise ValueError("Expected one matching QR producer")
            qa = qa_norm.prepare(
                worker, qa_inputs, batch=batch, device_ids=devices, cores=placement, token_count=token_count
            )
            inputs = dict(inputs, qr_source=pending_source(qa))
        if producer:

            def key(ep):
                return ep.address.identity, ep.address.base, ep.nbytes, ep.child, ep.core

            if not source or {key(e.target) for e in producer} != {
                key(r[n]) for r in source["shards"] for n in ("payload", "scale")
            }:
                raise ValueError("Fixture must produce exactly the declared QR shards")
        fixture = indexer_exchange.prepare(
            batch,
            ((e.source, e.target) for e in producer),
            device_ids=devices,
            kernel=120,
            group=1,
            destinations=tuple(e.target for e in producer),
        )
        binding = prepare_in_graph(batch, inputs, device_ids=devices, placement=placement, producer=fixture, qa=qa)
    return binding


def pending_source(qa):
    packets = qa.output_endpoints
    shards = []
    for rank in range(len(packets["qr_codes"])):
        codes, scales = packets["qr_codes"][rank], packets["qr_scales"][rank]
        shards.append(dict(owner=rank, row=rank // 10, column=rank % 10 * 128, payload=codes, scale=scales))
    rows = len(shards) // 10
    return dict(shape=[rows, 1280], scale_shape=[rows, 40], ready_after_task=0, shards=shards)


def prepare_in_graph(batch, inputs, *, device_ids, placement=None, producer=None, qa=None):
    cores, count, owners, logical_rank = _placement(inputs)
    rows = tuple(tuple(physical_core_id(region_owner(c, i), placement) for i in range(count)) for c in range(4))
    plan = inputs["plan"]
    qr = None
    if "qr_source" in inputs:
        if plan.qr_width != 1280 or not inputs["mode"]:
            raise ValueError("Bound QA requires arithmetic K1280")
        qr = validate_source(
            (batch.worker.device_memory(),),
            inputs["qr_source"],
            plan.query_count,
            members=range(cores),
            device_ids=device_ids,
        )
        if type(qr["ready_after_task"]) is int and producer is None and qa is None:
            raise ValueError("Pending QR needs its actual producer")
        if placement is None:
            rows = _align_receivers(inputs, qr, rows, owners)
    locations = []
    fields = {}
    states = pack_initial_states(inputs, cores)
    sizes = {name: max(128, *(len(s[name]) for s in states)) for name in NATIVE_FIELDS}
    panel = _host_panel(inputs) if inputs["mode"] and qr is None else None
    receiving = {t.core for t in plan.qb_tasks}
    models = {}
    for rank, state in enumerate(states):
        region, i = placement_of(owners[rank], cores)
        core = rows[region][i]
        locations.append((0, core, device_ids[0]))
        # The observed code and scale fields share the exact model allocation used by QB.
        panel_bytes = sizes["qb_weights"]
        models[rank] = _allocate(batch, core, panel_bytes + sizes["qb_scales"])
        fields[rank, "qb_weights"] = models[rank].slice(0, panel_bytes)
        fields[rank, "qb_scales"] = models[rank].slice(panel_bytes, sizes["qb_scales"])
        for name in NATIVE_FIELDS:
            data = state[name].ljust(sizes[name], b"\0")
            if name == "destination" and panel and rank in receiving:
                data = bytearray(data)
                for offset, raw in zip((64, 64 + 64 * plan.qr_width), panel, strict=True):
                    data[offset : offset + len(raw)] = raw
                data = bytes(data)
            if (rank, name) not in fields:
                fields[rank, name] = _allocate(batch, core, sizes[name])
            state[name] = data
    projections, posts, writes = _arithmetic(batch, inputs, rows, cores, logical_rank, states, fields, models)
    for ep in writes:
        batch.output(indexer_exchange.operand(batch, ep))
    members = tuple((c, k) for c, k, _ in locations)
    transfers = []
    for phase, exchange in enumerate(plan.exchanges()):
        moves = () if phase == 0 and panel else tuple(_routes(inputs, fields, phase, exchange, qr))
        sites = set(members) | {(e.child, e.core) for pair in moves for e in pair}
        writes.extend(dst for _, dst in moves)
        sources = destinations = None
        if projections and phase == 0:
            destinations = tuple(e for row in projections for e in row[1:3])
            if producer:
                sources = tuple(dst for _, dst in producer.transfers)
            elif qa is not None:
                sources = tuple(shard[name] for shard in qr["shards"] for name in ("payload", "scale"))
        elif projections and phase == 1:
            sources = tuple(row[0] for row in projections)
            destinations = tuple(row[1] for row in posts)
        transfers.append(
            indexer_exchange.prepare(
                batch,
                moves,
                device_ids=device_ids,
                kernel=inputs.get("gather_kernel_id", 1),
                group=4 + phase,
                members=tuple(sites),
                sources=sources,
                destinations=destinations,
            )
        )
    _initialize(batch, writes, fields, states)
    return _binding(batch, inputs, fields, locations, producer, transfers, projections, posts, qa=qa)


def prepare_packet(batch, inputs, *, device_ids, placement=None, kernel=0, gather=1, qa=None):
    """One-token LI uses 32 complete-head producers and the actual packet readers."""
    positions, receivers, jobs, qr = _packet_jobs(inputs, (batch.worker.device_memory(),), device_ids, placement)
    fields = {}
    for rank in sorted(jobs.keys() | set(receivers)):
        core = positions[rank][1]
        if rank in receivers:
            rope = fields[rank, "rope"] = _allocate(batch, core, 16384)
            batch.input(indexer_exchange.operand(batch, rope.slice(8192, 8192)), data=0)
    projections = []
    posts = []
    incoming = []
    halves = []
    for rank, task in jobs.items():
        core = positions[rank][1]
        b, e = task.channels
        output = fields[rank, "rope"] if rank in receivers else _allocate(batch, core, 256)
        local = 2 * b if rank in receivers else 0
        piece = output.slice(local, 256)
        batch.output(indexer_exchange.operand(batch, piece))
        halves.append((b, piece))
        panel = fields[rank, "qr"] = _allocate(batch, core, 10560)
        if qr:
            incoming.extend(_qr_moves(qr, panel, 0, 10240))
            batch.input(indexer_exchange.operand(batch, panel.slice(1280, 8960)), data=0)
            batch.input(indexer_exchange.operand(batch, panel.slice(10280, 280)), data=bytes([127]) * 280)
        else:
            batch.input(indexer_exchange.operand(batch, panel), data=b"".join(_host_panel(inputs)))
        jobs_for_rank = [(b + 64 * j, [local + 128 * j] + [0xFFFFFFFF] * 7) for j in range(2)]
        projections.append(
            _projection(
                batch,
                core,
                inputs,
                output,
                panel.slice(0, 10240),
                panel.slice(10240, 320),
                jobs_for_rank,
                _input(batch, core, inputs["weight_payload"][b:e].tobytes() + inputs["weight_scales"][b:e].tobytes()),
                128 * 1280,
            )
        )
    moves = []
    for rank in receivers:
        core = positions[rank][1]
        rope = fields[rank, "rope"]
        for start, src in halves:
            dst = rope.slice(2 * start, 256)
            if src != dst:
                moves.append((src, dst))
        records = fields[rank, "records"] = _allocate(batch, core, 2176)
        batch.output(indexer_exchange.operand(batch, records))
        matrix = _input(batch, core, inputs["hadamard_transpose"].tobytes())
        factor = _input(batch, core, struct.pack("<f", inputs["sine"][8, 0]))
        posts.append(_post(batch, core, inputs, records, rope, [(0, 0)], matrix, factor))
    sites = set(positions) | {(ep.child, ep.core) for move in incoming for ep in move}
    if (qa is not None) != (qr is not None):
        raise ValueError("Bound LI must provide its QA producer")
    packets = None
    if qa is not None:
        expected = pending_source(qa)
        packets = tuple(shard[name] for shard in expected["shards"][:10] for name in ("payload", "scale"))
        if packets != tuple(shard[name] for shard in qr["shards"] for name in ("payload", "scale")):
            raise ValueError("LI and QA disagree on the QR publication")
    transfers = (
        indexer_exchange.prepare(
            batch,
            incoming,
            device_ids=device_ids,
            kernel=gather,
            group=4,
            members=tuple(sites),
            sources=packets,
            destinations=tuple(e for row in projections for e in row[1:3]),
        ),
        indexer_exchange.prepare(
            batch,
            moves,
            device_ids=device_ids,
            kernel=gather,
            group=5,
            members=positions,
            sources=tuple(row[0] for row in projections),
            destinations=tuple(row[1] for row in posts),
        ),
        None,
        None,
    )
    return _binding(
        batch,
        dict(inputs, kernel_id=kernel, packet=True),
        fields,
        [(0, k, device_ids[0]) for _, k in positions],
        None,
        transfers,
        projections,
        posts,
    )


# ── Execution ─────────────────────────


@dataclass(frozen=True)
class Binding:
    batch: object
    args: TaskArgs
    fields: dict
    placement: tuple
    transfers: tuple
    inputs: dict
    allocations: tuple
    producer: object
    qa: object

    def launch(self, handle, config=None):
        _require_idle(self.batch.worker)
        return self.batch.launch(handle, self.args, config)


# ── Private Implementation ────────────


def placement_of(owner, cores):
    """Map a logical owner to its four-region rank segment."""
    if cores == CORES:
        return divmod(owner, ROWS * COLUMNS)
    return owner % RETICLES, owner // RETICLES


def owner_at(region, block, cores):
    if cores == CORES:
        return region * ROWS * COLUMNS + block
    return RETICLES * block + region


def validate_residents(cores, scope_owners, roles):
    if type(cores) is not int or cores < 1 or cores % RETICLES or cores > CORES:
        raise ValueError("Q resident owners must be a positive multiple of four, at most 120")
    owners = tuple(scope_owners)
    if len(owners) != cores or any(type(owner) is not int for owner in owners) or set(owners) != set(range(cores)):
        raise ValueError("Q scope requires a permutation of every resident owner")
    if any(type(role) is not int or not 0 <= role < cores for role in roles):
        raise ValueError("Q role falls outside the resident owner set")
    return owners


GUARD = 0xA5


def landing_spans(plan, phase, offset, count):
    """Yield logical offsets, padded destination offsets and contiguous lengths."""
    end = offset + count
    while offset < end:
        if phase == 0:
            boundary = plan.query_count * plan.qr_width
            physical = offset if offset < boundary else 64 * plan.qr_width + offset - boundary
            stop = min(end, boundary) if offset < boundary else end
        elif phase == 1:
            query_bytes = plan.q_width * 2
            query, within = divmod(offset, query_bytes)
            physical = query * 64 * 128 * 2 + within
            stop = min(end, (query + 1) * query_bytes)
        else:
            physical, stop = offset, end
        yield offset, physical, stop - offset
        offset = stop


def pack_initial_states(inputs, cores):
    """Pack logical arrays into the device ABI without computing expected outputs."""
    p = inputs["plan"]
    p.validate()
    q, k, _n = p.query_count, p.qr_width, p.q_width
    stride = inputs["phase_stride"]
    wp = inputs["weight_payload"]
    ws = inputs["weight_scales"]
    sine = inputs["sine"]
    cosine = inputs["cosine"]
    initial_sources = inputs["sources"]
    states = []
    for c in range(cores):
        qt = []  # QR shards are prequantized.
        bt = []
        for t in p.qb_tasks:
            if t.core == c:
                bt.extend((t.rows, (b, b + 64)) for b in range(t.channels[0], t.channels[1], 64))
        posts = [qi for qi, receivers in enumerate(p.li_receivers) if c in receivers]
        task_bytes = b"".join(struct.pack("<4I", *t.rows, *t.channels) for t in qt)
        task_bytes += b"".join(struct.pack("<4I", *rows, *channels) for rows, channels in bt)
        task_bytes += b"".join(struct.pack("<4I", qi, qi + 1, 0, p.heads) for qi in posts)
        header = struct.pack(
            "<10I",
            1,
            inputs["mode"],
            q,
            k,
            p.heads,
            inputs["quant_mode"],
            len(qt),
            len(bt),
            len(posts),
            stride,
        )
        wb = b"".join(wp[b:en].tobytes() for rows, (b, en) in bt)
        sb = b"".join(ws[b:en].tobytes() for rows, (b, en) in bt)
        destination = np.full(4 * stride, GUARD, np.uint8)
        destination[64 : 64 + 64 * k] = 0
        destination[64 + 64 * k : 64 + 64 * k + 64 * k // 32] = 127
        destination[stride + 64 : stride + 64 + q * 64 * 128 * 2] = 0
        record_bytes = np.full(128 + q * p.heads * 68, GUARD, np.uint8)
        rotates = inputs["mode"] and any(begin % 128 for _, (begin, _) in bt)
        transforms = inputs["mode"] and posts and inputs["quant_mode"] != 2
        initial = dict(
            header=header,
            tasks=task_bytes,
            source=initial_sources[c].tobytes(),
            destination=destination.tobytes(),
            qb_weights=wb,
            qb_scales=sb,
            sine=sine[:16].tobytes() if rotates or transforms else b"",
            cosine=cosine[:16].tobytes() if rotates else b"",
            hadamard=inputs["hadamard_transpose"].tobytes() if transforms else b"",
            records=record_bytes.tobytes(),
        )
        states.append(initial)
    return states


NATIVE_FIELDS = (
    "header",
    "tasks",
    "source",
    "destination",
    "qb_weights",
    "qb_scales",
    "sine",
    "cosine",
    "hadamard",
    "records",
)


def _placement(inputs):
    cores = inputs.get("resident_cores", max(8, q_core_count(inputs)))
    owners = validate_residents(cores, inputs.get("scope_owners", range(cores)), resident_roles(inputs["plan"]))
    count = cores // 4
    logical_rank = {owner: rank for rank, owner in enumerate(owners)}
    return cores, count, owners, logical_rank


def _align_receivers(inputs, source, rows, owners):
    """Select the most QR-local sites without reassigning observed logical rows."""
    ids = {j.core for j in inputs["plan"].qb_tasks}
    sites = [placement_of(slot, len(owners)) for slot in owners]
    available = {}
    for shard in source["shards"]:
        e = shard["payload"]
        available[e.core] = available.get(e.core, 0) + e.nbytes + shard["scale"].nbytes
    result = [list(row) for row in rows]
    for c, row in enumerate(rows):
        active = [b for i, (child, b) in enumerate(sites) if child == c and i in ids]
        ordered = sorted(range(len(row)), key=lambda b: (-available.get(row[b], 0), b not in active, b))
        wanted = ordered[: len(active)]
        for left, right in zip(
            (b for b in active if b not in wanted), (b for b in wanted if b not in active), strict=True
        ):
            result[c][left], result[c][right] = row[right], row[left]
    return tuple(tuple(row) for row in result)


def _routes(inputs, fields, phase, plan, qr):
    if phase == 0 and qr is not None:
        for rank in dict.fromkeys(t.core for t in inputs["plan"].qb_tasks):
            yield from _qr_moves(qr, fields[rank, "destination"], 64, 64 + 64 * 1280)
        return
    base = phase * inputs["phase_stride"] + 64
    for part in plan.segments:
        for logical, physical, length in landing_spans(inputs["plan"], phase, part.destination_offset, part.count):
            start = base + part.source_offset + logical - part.destination_offset
            source = fields[part.source, "source"].slice(start, length)
            target = fields[part.receiver, "destination"].slice(base + physical, length)
            yield source, target


def _qr_moves(qr, destination, code_offset, scale_offset):
    for shard in qr["shards"]:
        i = shard["row"] * 1280 + shard["column"]
        yield shard["payload"], destination.slice(code_offset + i, 128)
        yield shard["scale"], destination.slice(scale_offset + i // 32, 4)


def _host_panel(inputs):
    """Assemble the provided prequantized rows without regenerating any values."""
    p = inputs["plan"]
    codes = np.zeros((8, p.qr_width), "u1")
    scales = np.full((8, p.qr_width // 32), 127, "u1")
    for task in p.qr_tasks:
        b, e = task.channels
        raw = inputs["sources"][task.core]
        for r in range(*task.rows):
            a = 64 + r * p.qr_width + b
            codes[r, b:e] = raw[a : a + e - b]
            a = 64 + p.query_count * p.qr_width + (r * p.qr_width + b) // 32
            scales[r, b // 32 : e // 32] = raw[a : a + (e - b) // 32]
    return codes.tobytes(), scales.tobytes()


def _packet_jobs(inputs, memories, devices, placement):
    plan = inputs["plan"].validate()
    if (
        plan.query_count != 1
        or plan.qr_width != 1280
        or plan.heads != 32
        or len(plan.qb_tasks) != 32
        or {t.channels for t in plan.qb_tasks} != {(i, i + 128) for i in range(0, 4096, 128)}
        or any(t.rows != (0, 1) for t in plan.qb_tasks)
    ):
        raise ValueError("LI requires one token and thirty-two complete K1280 heads")
    count = len(inputs["sources"])
    validate_residents(count, range(count), resident_roles(plan))
    positions = []
    for owner in range(count):
        c, b = placement_of(owner, count)
        positions.append((0, physical_core_id(region_owner(c, b), placement)))
    receivers = plan.li_receivers[0]
    producer = inputs.get("qr_source")
    qr = None
    available = {}
    if producer is not None:
        wait_for_source(producer)
        qr = validate_source(memories, producer, 1, members=range(count), device_ids=devices)
        for shard in qr["shards"]:
            e = shard["payload"]
            site = e.child, e.core
            available[site] = available.get(site, 0) + e.nbytes + shard["scale"].nbytes
    requested = {t.core for t in plan.qb_tasks}

    def price(rank):
        saved = available.get(positions[rank], 0) + 256 * int(rank in receivers)
        return -saved, rank not in requested, rank

    selected = sorted(sorted(range(count), key=price)[: len(plan.qb_tasks)])
    jobs = dict(zip(selected, plan.qb_tasks, strict=True))
    return positions, receivers, jobs, qr


def wait_for_source(source):
    """Complete an external QR Run before planning its reader on the same Worker."""
    if not isinstance(source, dict):
        raise ValueError("Q requires an explicit QR source")
    ready = source.get("ready_after_task")
    if isinstance(ready, RunHandle):
        ready.wait()


def validate_source(memories, source, query_count, *, members, device_ids=(0,)):  # noqa: PLR0912
    if not isinstance(source, dict):
        raise ValueError("Q requires an explicit QR source")
    shape = source.get("shape")
    if (
        type(query_count) is not int
        or not isinstance(shape, (tuple, list))
        or len(shape) != 2
        or type(shape[0]) is not int
        or not 1 <= query_count <= shape[0] <= 8
        or shape[1] != 1280
        or source.get("scale_shape") != [shape[0], 40]
    ):
        raise ValueError("QR source requires codes [Q,1280] and scales [Q,40]")
    ready = source.get("ready_after_task")
    if not (isinstance(ready, (TaskHandle, RunHandle)) or type(ready) is int and ready >= 0):
        raise ValueError("QR producer needs a real completion or a declared stage with launch dependencies")
    devices = tuple(device_ids)
    members = set(members)
    shards = {}
    owners = {}
    for shard in source.get("shards", []):
        owner, row, column = (shard.get(key) for key in ("owner", "row", "column"))
        if (
            type(owner) is not int
            or owner not in members
            or type(row) is not int
            or not 0 <= row < shape[0]
            or type(column) is not int
            or column not in range(0, 1280, 128)
            or (row, column) in shards
        ):
            raise ValueError("invalid QR source shard")
        normalized = dict(shard)
        for key, size in (("payload", 128), ("scale", 4)):
            endpoint = shard.get(key)
            if (
                not isinstance(endpoint, Endpoint)
                or endpoint.nbytes != size
                or endpoint.device_id != devices[endpoint.child]
            ):
                raise ValueError("QR shard requires an exact actual bounded SRAM Endpoint: " + key)
            window = memories[endpoint.child].get_base_addr(coreid=endpoint.core)
            offset = endpoint.address.base - window.base
            declared = shard.get(key + "_offset", offset)
            if (
                type(declared) is not int
                or declared != offset
                or not 0 <= offset <= (1 << 32) - size
                or offset > window.nbytes
                or size > window.nbytes - offset
            ):
                raise ValueError("QR source shard exceeds its SRAM region or offset basis")
            location = (endpoint.child, endpoint.core, endpoint.device_id)
            if owner in owners and owners[owner] != location:
                raise ValueError("one logical QR owner names inconsistent physical SRAM owners")
            owners[owner] = location
            normalized[key + "_offset"] = offset
        shards[row, column] = normalized
    allocations = source.get("allocations")
    if allocations is None:
        allocations = [(shard["owner"], shard[key]) for shard in shards.values() for key in ("payload", "scale")]
    normalized_allocations = []
    for owner, endpoint in allocations:
        if owner not in members or not isinstance(endpoint, Endpoint) or endpoint.device_id != devices[endpoint.child]:
            raise ValueError("invalid QR producer allocation")
        window = memories[endpoint.child].get_base_addr(coreid=endpoint.core)
        relative = endpoint.address.base - window.base
        if relative < 0 or relative > window.nbytes or endpoint.nbytes > window.nbytes - relative:
            raise ValueError("QR allocation exceeds actual SRAM")
        normalized_allocations.append((owner, endpoint))
    for shard in shards.values():
        for key in ("payload", "scale"):
            endpoint = shard[key]
            containing = [
                allocation
                for owner, allocation in normalized_allocations
                if owner == shard["owner"]
                and (allocation.child, allocation.core, allocation.device_id)
                == (endpoint.child, endpoint.core, endpoint.device_id)
                and allocation.address.base <= endpoint.address.base
                and endpoint.nbytes <= allocation.nbytes - (endpoint.address.base - allocation.address.base)
            ]
            if len(containing) != 1:
                raise ValueError("QR shard requires one actual declared producer region")
    if len(shards) != shape[0] * 10:
        raise ValueError("QR source requires ten shards per token")
    return dict(
        shape=[query_count, 1280],
        scale_shape=[query_count, 40],
        ready_after_task=ready,
        allocations=tuple(normalized_allocations),
        shards=[shards[row, col] for row in range(query_count) for col in range(0, 1280, 128)],
    )


def physical_core_id(owner, placement):
    return placement[owner] if placement is not None else 36 * (owner // 30) + owner % 30


def region_owner(region, local):
    return 30 * region + local


def _allocate(batch, core, size):
    memory = batch.worker.device_memory()
    addresses = memory.alloc_local((core,), shape=(size,), dtype=DataType.UINT8)
    batch.callback(memory.free_local, addresses)
    return Endpoint(addresses[0], size, 0, core, batch.worker._config.get("device_id", 0))


def _input(batch, core, data):
    ep = _allocate(batch, core, len(data))
    batch.input(indexer_exchange.operand(batch, ep), data=data)
    return ep


def _projection(batch, core, inputs, dst, codes, scales, jobs, model, scale_offset):
    width = inputs["plan"].qr_width
    control = bytearray()
    n = len(jobs)
    for j, (ch, offsets) in enumerate(jobs):
        control += struct.pack(
            "<16I", n, width, ch, j * 64 * width, scale_offset + j * 2 * width, n * 64, n * 64 + 4096, 0, *offsets
        )
    if any(ch % 128 for ch, _ in jobs):
        control += inputs["sine"][:16].tobytes() + inputs["cosine"][:16].tobytes()
    return dst, codes, scales, _input(batch, core, bytes(control)), model


def _post(batch, core, inputs, dst, rope, offsets, matrix, factor):
    profile = inputs["quant_mode"]
    if profile not in (0, 1):
        raise ValueError("Expected a packet quantization profile")
    data = b"".join(struct.pack("<5I44x", len(offsets), inputs["plan"].heads, profile, at, out) for at, out in offsets)
    return dst, rope, _input(batch, core, data), matrix, factor


def _binding(batch, inputs, fields, locations, producer, transfers, projections, posts, qa=None):
    qr, rope, latent, weight = transfers
    stages = (producer, qr, rope, latent, weight)
    args = TaskArgs()
    words = [
        sum(1 << i for i, stage in enumerate(stages) if stage),
        int(inputs.get("packet", False)),
        inputs.get("kernel_id", 0),
        len(posts),
        len(projections),
    ]
    if not inputs.get("packet", False):
        prefix = [int(qa is not None)]
        if qa is not None:
            qa_args = qa.args
            for j in range(qa_args.tensor_count()):
                args.add_tensor(qa_args.tensor(j), qa_args.tag(j))
            prefix.extend(qa_args.scalar(j) for j in range(qa_args.scalar_count()))
        words = prefix + words
    if producer:
        words.append(len(producer.transfers))
        for _, target in producer.transfers:
            args.add_tensor(target.tensor(), TensorArgType.INOUT)
    _bind_arithmetic(args, words, posts, projections, qr)
    for stage in stages:
        if stage:
            part = stage.arguments[0]
            for j in range(part.tensor_count()):
                args.add_tensor(part.tensor(j), part.tag(j))
            for j in range(part.scalar_count()):
                words.append(part.scalar(j))
    for word in words:
        args.add_scalar(word)
    if "qr_source" in inputs and isinstance(inputs["qr_source"]["ready_after_task"], TaskHandle):
        args.add_dep(inputs["qr_source"]["ready_after_task"])
    metadata = tuple(
        dict(owner=r, core=ep.core, child=0, device=ep.device_id, address=ep.address.base, bytes=ep.nbytes)
        for (r, _), ep in fields.items()
    )
    return Binding(batch, args, fields, tuple(locations), tuple(transfers), inputs, metadata, producer, qa)


def _arithmetic(batch, inputs, rows, cores, logical_rank, states, fields, models):
    plan = inputs["plan"]
    projections = []
    posts = []
    writes = []
    if inputs["mode"]:
        for c, row in enumerate(rows):
            for i, core in enumerate(row):
                rank = logical_rank[owner_at(c, i, cores)]
                state = states[rank]
                qb, npost = struct.unpack_from("<2I", state["header"], 28)
                tasks = list(struct.iter_unpack("<4I", state["tasks"]))
                dst = fields[rank, "destination"]
                if qb:
                    source = fields[rank, "source"].slice(
                        inputs["phase_stride"] + 64, 2 * plan.query_count * plan.q_width
                    )
                    width = plan.qr_width
                    jobs = []
                    for a, b, ch, _ in tasks[:qb]:
                        offsets = []
                        for t in range(8):
                            at = 2 * (t * plan.q_width + ch)
                            offsets.append(at if a <= t < b else 0xFFFFFFFF)
                            if a <= t < b:
                                writes.append(source.slice(at, 128))
                        jobs.append((ch, offsets))
                    projections.append(
                        _projection(
                            batch,
                            core,
                            inputs,
                            source,
                            dst.slice(64, 8 * width),
                            dst.slice(64 + 64 * width, 8 * width // 32),
                            jobs,
                            models[rank],
                            fields[rank, "qb_weights"].nbytes,
                        )
                    )
                if npost:
                    records = fields[rank, "records"]
                    rope = dst.slice(inputs["phase_stride"] + 64, plan.query_count * 16384)
                    offsets = [(t * 16384, 64 + t * plan.heads * 68) for t, _, _, _ in tasks[qb : qb + npost]]
                    writes.extend(records.slice(off, plan.heads * 68) for _, off in offsets)
                    posts.append(
                        _post(
                            batch,
                            core,
                            inputs,
                            records,
                            rope,
                            offsets,
                            fields[rank, "hadamard"],
                            fields[rank, "sine"].slice(2048, 4),
                        )
                    )
    return projections, posts, writes


def _initialize(batch, writes, fields, states):
    # Initialize the original guards only outside the physical intervals written by tasks.
    intervals = {}
    for ep in writes:
        intervals.setdefault(ep.core, []).append((ep.address.base, ep.address.base + ep.nbytes))
    for (rank, name), ep in fields.items():
        start = ep.address.base
        end = start + ep.nbytes
        cursor = start
        for a, b in sorted(intervals.get(ep.core, [])) + [(end, end)]:
            if a < start or a > end or (a == end and b != end):
                continue
            if a < cursor or b > end:
                raise ValueError("overlapping Q destinations")
            if a > cursor:
                piece = ep.slice(cursor - start, a - cursor)
                batch.input(indexer_exchange.operand(batch, piece), data=states[rank][name][cursor - start : a - start])
            cursor = b


def _require_idle(worker):
    if getattr(worker, "_dsv41_pending", None) is not None or getattr(worker, "_dsv41_lost_registration", ()):
        raise RuntimeError("Worker requires teardown before another Indexer invocation")


def _bind_arithmetic(args, words, posts, projections, qr):
    # A complete local head writes directly into the Post row. Bind that row only once.
    local = {row[1].core: row[1] for row in posts}
    for group in (posts, projections):
        cores = bytes(row[0].core for row in group)
        for j in range(0, len(cores), 8):
            words.append(int.from_bytes(cores[j : j + 8], "little"))
        for row in group:
            for j, ep in enumerate(row):
                if group is projections and j == 0 and local.get(ep.core) == ep:
                    continue
                mutable = (
                    j == 0 or (group is posts and j == 1) or (group is projections and j in (1, 2) and qr is not None)
                )
                args.add_tensor(ep.tensor(), TensorArgType.INOUT if mutable else TensorArgType.INPUT)
