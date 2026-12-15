# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Versioned LI frontend contract. Ranges are elements, exchange offsets bytes.

Stage roles reuse physical cores sequentially. An unsupported reduction is a
launch error, not a request to pad the member list with idle cores.
"""

import struct
from dataclasses import asdict, dataclass
from functools import cached_property

VERSION = 1
SUM_MEMBERS = (8, 32, 36, 80, 128, 144)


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
        if any(type(c) is not int or not 0 <= c < 144 for c in self.members):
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

    @cached_property
    def _by_receiver(self):
        """One validation and ordered partition for this immutable exchange."""
        self.validate()
        by_receiver = {member: [] for member in self.members}
        for segment in self.segments:
            if segment.count:
                by_receiver[segment.receiver].append(segment)
        return by_receiver

    def wire(self, core, members=None):
        """Device Segment is four uint32: source rank, src, dst, byte count."""
        segments = self._by_receiver.get(core, ())
        ranks = {c: r for r, c in enumerate(self.members if members is None else members)}
        if not set(self.members) <= set(ranks):
            raise ValueError("execution group does not contain exchange members")
        return b"".join(
            struct.pack("<4I", ranks[s.source], s.source_offset, s.destination_offset, s.count) for s in segments
        )


@dataclass(frozen=True)
class ReductionPlan:
    members: tuple
    rows: int
    cols: int
    owner: int
    dtype: str = "fp32"
    order: str = "rank_ascending"

    def validate(self, launch=False):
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
        if type(t.core) is not int or not 0 <= t.core < 144:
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
        if any(not 0 <= c < 144 for row in self.li_receivers for c in row):
            raise ValueError("invalid LI receiver core")
        if len(self.k_token_owners) != self.query_count or any(not 0 <= c < 144 for c in self.k_token_owners):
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
                    not 0 <= t.core < 144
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
    li_receivers = (
        tuple(tuple(range(r * 16, (r + 1) * 16)) for r in range(query_count))
        if li_receivers is None
        else tuple(tuple(x) for x in li_receivers)
    )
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


def q_core_count(inputs):
    p = inputs["plan"]
    # This executor covers Q arithmetic and four exchanges; weights projection
    # and SUM use the separate eighty-core executable. Count only resident roles.
    roles = [t.core for ts in (p.qr_tasks, p.qb_tasks, p.wk_tasks) for t in ts] + [p.weights_owner]
    return 1 + max(roles + list(p.k_token_owners) + [c for row in p.li_receivers for c in row])
