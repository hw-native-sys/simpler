# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Specialize one sparse AllToAllV per set of resident tensor edges."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ..collective_build import compile_core
from ..tensor_transfer import _validate_edges, reject_source_destination_overlaps

HERE = Path(__file__).parent


def _array(values):
    return "{" + ",".join(str(int(v)) for v in values) + "}"


class Plan:
    def __init__(self, edges, memories, devices, tag):
        if tag not in ("Attention", "Rotation", "KInput", "KCache", "KProducer"):
            raise ValueError("unknown collective transfer tag")
        if len(devices) != 4 or len(set(devices)) != 4 or not edges:
            raise ValueError("expected four distinct devices and at least one transfer")
        _validate_edges(edges, memories, devices)
        reject_source_destination_overlaps(
            [(e.source, 0, e.source.nbytes) for e in edges], [(e.target, 0, e.target.nbytes) for e in edges]
        )
        self.devices = tuple(devices)
        reads, writes = defaultdict(list), defaultdict(list)
        for edge in edges:
            reads[edge.source.child, edge.source.core].append(edge)
            writes[edge.target.child, edge.target.core].append(edge.target)
        self.publications = [sorted({child for child, _ in reads})]
        self.consumptions = [sorted({child for child, _ in writes})]
        self.members = sorted(reads.keys() | writes.keys())
        ranks = {key: rank for rank, key in enumerate(self.members)}
        self.arguments = defaultdict(list)
        self.padding = {}
        bases = {}
        offsets = []
        capacity = 0
        for child, core in self.members:
            window = memories[child].get_base_addr(coreid=core)
            targets = sorted(writes[child, core], key=lambda t: t.address.base)
            if targets:
                start = targets[0].address.base
                end = start
                for target in targets:
                    if target.address.base < end:
                        raise ValueError("overlapping collective targets")
                    end = target.address.base + target.nbytes
                bases[child, core] = start
                capacity = max(capacity, end - start)
                offsets.append(start - window.base)
            else:
                offsets.append(None)
        first, parts, waves = [0], [], 0
        origins = []
        for rank, key in enumerate(self.members):
            child, core = key
            window = memories[child].get_base_addr(coreid=core)
            sources = [e.source for e in reads[key]]
            start = min(t.address.base for t in sources or writes[key])
            end = max(t.address.base + t.nbytes for t in sources or writes[key])
            # A send-only member has no incoming blocks. Keep its unused slot disjoint.
            if offsets[rank] is None:
                offsets[rank] = 0 if start - window.base >= capacity else end - window.base
            if offsets[rank] + capacity > window.nbytes:
                raise ValueError("collective receive span exceeds local SRAM")
            # Declare the full read/write span to the scheduler, including the
            # receive region on dual-role cores. Source displacements stay local.
            low = min(start, bases.get(key, start))
            high = max(end, max((t.address.base + t.nbytes for t in writes[key]), default=end))
            origins.append(start - low)
            self.arguments[child].append(
                (window + (low - window.base)).tensor(shapes=(high - low,), dtype=DataType.UINT8)
            )
            pairs = Counter()
            for edge in reads[key]:
                target = edge.target
                dst = target.child, target.core
                # AllToAllV has one block per directed pair per invocation.
                parts.append(
                    _array(
                        (
                            pairs[dst],
                            ranks[dst],
                            edge.source.address.base - start,
                            target.address.base - bases[dst],
                            target.nbytes,
                        )
                    )
                )
                pairs[dst] += 1
                waves = max(waves, pairs[dst])
            first.append(len(parts))
        self.width = max(map(len, self.arguments.values()))
        for child, tensors in self.arguments.items():
            if len(tensors) < self.width:
                # Uniform chip ABI. Use distinct, never-dereferenced bytes on an inactive core.
                unused = next(core for core in range(30) if (child, core) not in ranks)
                window = memories[child].get_base_addr(coreid=unused)
                self.padding[child] = [
                    (window + i * 64).tensor(shapes=(1,), dtype=DataType.UINT8)
                    for i in range(self.width - len(tensors))
                ]
        self.places = bytes(4 * core + child for child, core in self.members)
        self.route = (
            f"constexpr Transfer Tag = {tag};\n"
            f"constexpr unsigned Waves = {waves};\n"
            f"constexpr unsigned Source[] = {_array(origins)};\n"
            f"constexpr unsigned First[] = {_array(first)};\n"
            "constexpr Part Parts[] = {" + ",".join(parts) + "};\n"
            "constexpr wse::DmaTag Tags[][1] = {" + ",".join("{{Tag," + str(int(v)) + "}}" for v in offsets) + "};\n"
            f"constexpr uint64_t Capacities[] = {_array([capacity])};\n"
        )

    def register(self, worker, *, build_dir, pto_isa_root=None):
        directory = Path(build_dir) / sha256(self.route.encode()).hexdigest()[:16]
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "route.inc").write_text(self.route)
        compiler = KernelCompiler("wsesim")
        core = compile_core(
            compiler, HERE / "kernel.cpp", [D.INOUT], directory, pto_isa_root, includes=[str(directory)]
        )
        return worker.register(
            ChipCallable.build(
                signature=[D.INOUT] * self.width + [D.SCALAR] * (5 + (len(self.members) + 3) // 4),
                func_name="aicpu_orchestration_entry",
                binary=compiler.compile_orchestration(
                    "host_build_graph", str(HERE / "orchestration.cpp"), build_dir=str(directory)
                ),
                children=[(0, core)],
            )
        )

    def launch(self, orch, handle, config, *, dependencies=()):
        arguments = []
        for child, tensors in self.arguments.items():
            args = TaskArgs()
            # Grouped calls share a signature. Only local active blocks are submitted.
            for tensor in tensors + self.padding.get(child, []):
                args.add_tensor(tensor, TensorArgType.INOUT)
            for value in (len(self.members), *self.devices):
                args.add_scalar(value)
            for i in range(0, len(self.places), 4):
                args.add_scalar(int.from_bytes(self.places[i : i + 4], "little"))
            for dependency in dependencies:
                args.add_dep(dependency)
            arguments.append(args)
        return (orch.submit_next_level_group(handle, arguments, config, workers=list(self.arguments)),)
