# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build contracts shared by resident multilayer programs."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import NamedTuple


class Variant(NamedTuple):
    family: str
    compensated_wo: bool
    compensated_ffn: bool
    c2_gate: bool = False

    def implementations(self):
        """Map a leaf's local ID and compile option to the resident slot."""
        yield (101, self.compensated_wo), 247 if self.compensated_wo else 101
        yield (244, self.compensated_ffn), 245 if self.compensated_ffn else 248
        compensated_query = self.family != "swa"
        yield (17, compensated_query), 137 if compensated_query else 17
        reuse = self.family == "c2_reuse"
        yield (134, reuse), 251 if reuse else 134
        fused = self.family == "c2_full"
        if self.family in ("c2_full", "c1_full", "c1_reindex"):
            yield (130, fused), 249 if fused else 130
        if self.family in ("c1_full", "c2_full"):
            yield (132, fused), 250 if fused else 132

    @property
    def registrations(self):
        ids = {14: 246, 238: 238 if self.c2_gate else 252}
        ids.update((local, slot) for (local, _), slot in self.implementations())
        return ids


VARIANTS = MappingProxyType(
    {
        v.family: v
        for v in (
            Variant("swa", compensated_wo=False, compensated_ffn=False),
            Variant("c2_full", compensated_wo=True, compensated_ffn=False, c2_gate=True),
            Variant("c2_reuse", compensated_wo=True, compensated_ffn=False, c2_gate=True),
            Variant("c1_full", compensated_wo=True, compensated_ffn=True),
            Variant("c1_reindex", compensated_wo=False, compensated_ffn=True),
            Variant("c1_reuse", compensated_wo=False, compensated_ffn=True),
        )
    }
)


@dataclass(frozen=True)
class ProgramKernels:
    """Keep the selected CoreCallables alive and tied to their program-local slots."""

    children: tuple
    selected: MappingProxyType

    @classmethod
    def build(cls, contributions, variants, compiled):
        from ..layers.l0_swa.program import checked_children  # noqa: PLC0415

        # Each leaf records its implementation before the parent remaps the slot.
        # Equal signatures do not imply equal precision or compile flags.
        variants = tuple(variants)
        selected = {}
        for variant in variants:
            for choice, slot in variant.implementations():
                core = compiled.get(choice)
                if core is None or selected.setdefault(slot, core) is not core:
                    raise ValueError(f"Missing or conflicting {variant.family} implementation for K{slot}")
        for slot, core in contributions:
            selected.setdefault(slot, core)
        program = cls(tuple(checked_children(contributions)), MappingProxyType(selected))
        require_variants(program, variants)
        return program


def require_variants(program, variants):
    if not isinstance(program, ProgramKernels):
        raise ValueError("expected compiled multilayer kernels")
    children = program.children
    expected = {i for v in variants for i in v.registrations.values()}
    reserved = {i for v in VARIANTS.values() for pair in v.registrations.items() for i in pair}
    slots = {slot for slot, _ in children}
    actual = slots & reserved
    if actual != expected:
        raise ValueError(
            f"Kernel variant mismatch, missing {sorted(expected - actual)}, extra {sorted(actual - expected)}"
        )
    if len(slots) != len(children) or slots != program.selected.keys():
        raise ValueError("duplicate or changed multilayer kernel slots")
    for slot, core in children:
        if program.selected[slot] is not core:
            raise ValueError(f"Kernel variant mismatch at K{slot}")
    return children


def write_variants(out, variants):
    """Check the actual leaf selectors against the registration for each reachable family."""
    for v in dict.fromkeys(variants):
        name = f"{v.family}_variant"
        flags = ", ".join(str(b).lower() for b in (v.compensated_wo, v.compensated_ffn, v.c2_gate))
        print(f"constexpr variants::Layer {name}{{variants::Family::{v.family}, {flags}}};", file=out)
        ids = v.registrations
        for slot, selector in (
            (14, "qa_norm::kernel_id(true)"),
            (101, f"wo_projection::kernel_id({name}.compensated_wo)"),
            (238, f"gate::stage::kernel_id({name}.c2_gate)"),
            (244, f"ffn::kernel_id(ffn::graph_projection({name}.compensated_ffn))"),
            (17, f"window_qkv::kernel_id({name}.compensated_query())"),
            (134, f"sparse_attn::kernel_id({name}.reuse_attention())"),
            (130, f"indexer_q::kernel_id({name}.fused_index())"),
            (132, f"indexer_k::kernel_id({name}.fused_index())"),
        ):
            if slot in ids:
                print(f"static_assert({selector} == {ids[slot]});", file=out)


def stage_column(budgets, plans, core, weights, combine_bytes):
    """Only weight data needs packing. Workspace images are initialized once."""
    data = bytearray()
    total = 0
    if not weights and combine_bytes:
        for layer in plans:
            budgets.append((layer, "combine", core, False, combine_bytes))
            total += combine_bytes
    for layer, stages in plans.items():
        for stage, (images, sizes) in stages.items():
            value = (images if weights else sizes).get(core)
            if not value:
                continue
            if weights and not isinstance(value, bytes):
                raise TypeError(f"{stage} requires a read-only weight image")
            size = len(value) if weights else value
            if size <= 0:
                raise ValueError(f"invalid {stage} budget")
            total = (total + 127) // 128 * 128
            if weights:
                data.extend(bytes(total - len(data)))
                data.extend(value)
            budgets.append((layer, stage, core, weights, size))
            total += size
    if not total:
        raise ValueError(f"empty model or workspace on core {core}")
    return bytes(data) if weights else bytes(total)
