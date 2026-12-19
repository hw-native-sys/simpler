# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Lower a fixed operator layout to one ChipCallable with ordered native WSE tasks."""

import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, Tensor, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from . import tensor_transfer
from .exchange import native
from .host_binding import LayerStage, invocation_args

ROOT = Path(__file__).parent
FENCE = "fence"
COPY = "copy"


def _kernel_ids(kernels, gathers, *, fenced, copy):
    """Resolve symbolic stage keys once for both the C++ layout and child table."""
    if any(type(k) is not int or not 0 <= k <= 0xFFFFFFFF for k in (*kernels, *gathers)):
        raise ValueError("kernel IDs must be uint32")
    ids = {k: k for k in kernels}
    # Reserve every caller ID first. A standalone operator may give its
    # compute and gather the same ID because they used separate callables.
    occupied = set(kernels).union(gathers)
    free = (k for k in range(1 << 32) if k not in occupied)
    for k in sorted(gathers):
        ids["gather", k] = next(free) if k in kernels else k
    if fenced:
        ids[FENCE] = next(free)
    if copy:
        ids[COPY] = next(free)
    return ids


def _key(tensor):
    identity = tensor.buffer.identity
    return (
        identity,
        tensor.byte_offset,
        tuple(tensor.shapes),
        tuple(tensor.strides),
        tensor.dtype,
    )


def _values(items):
    return "{" + ",".join(str(int(value)) for value in items) + "}"


@dataclass
class Device:
    stages: list = field(default_factory=list)
    tensors: dict = field(default_factory=dict)
    writes: set = field(default_factory=set)
    views: dict = field(default_factory=dict)

    branches: list = field(default_factory=list)

    def cover(self, tensor, *, write):
        key = _key(tensor)
        self.tensors[key] = tensor
        if write:
            self.writes.add(key)

    def add(self, kernel, blocks, *, writes, groups=0, group_width=0):
        blocks = list(blocks)
        if not blocks:
            return
        count = len(blocks)
        nt, ns = len(blocks[0][1]), len(blocks[0][2])
        if nt > 11 or ns > 7 or groups not in (0, 4, 8) or (groups == 8 and count != 16):
            raise ValueError("invalid native operator stage")
        if group_width and (count, groups, group_width, ns) != (20, 4, 5, 2):
            raise ValueError("attention requires four five-Core groups")
        if groups and len({core for core, _, _ in blocks}) != count:
            raise ValueError("a Group task needs distinct Cores")
        if any(type(i) is not int or not 0 <= i < nt for i in writes) or len(set(writes)) != len(writes):
            raise ValueError("invalid writable operand indices")
        mask = sum(1 << index for index in writes)
        rows = []
        for core, tensors, scalars in blocks:
            if len(tensors) != nt or len(scalars) != ns or type(core) is not int or not 0 <= core < 30:
                raise ValueError("inconsistent Block signature or placement")
            keys = []
            for index, tensor in enumerate(tensors):
                key = _key(tensor)
                self.tensors.setdefault(key, tensor)
                if index in writes:
                    self.writes.add(key)
                keys.append(key)
            rows.append((core, keys, scalars))
        self.stages.append(((kernel, count, nt, ns, mask, groups, group_width), rows))

    def fold_views(self, *, compact=False):
        # Standalone arguments describe individual intervals. For a layer, use
        # one carrier per backing buffer to fit the Chip ABI. Native Blocks
        # still receive the exact subviews, never the intervening bytes.
        by_buffer = {}
        for key in self.tensors:
            identity, _, shape, strides, dtype = key
            if len(shape) != 1 or strides != (1,) or dtype != DataType.UINT8.value:
                continue  # Typed and multidimensional arguments retain their native ABI.
            # Native Operand.length == 0 denotes an unsliced parent.
            if not 0 < shape[0] <= 0xFFFFFFFF:
                raise ValueError("operator requires a nonempty uint32 byte span")
            by_buffer.setdefault(identity, []).append(key)
        for keys in by_buffer.values():
            spans, end, writable = [], 0, False
            for key in sorted(keys, key=lambda k: (k[1], -k[2][0])):
                start, size = key[1], key[2][0]
                if not spans or (
                    not compact and (start > end or (start == end and not (key in self.writes and writable)))
                ):
                    if spans:
                        self._fold(spans, end, writable)
                    spans, end, writable = [], start, False
                spans.append(key)
                end = max(end, start + size)
                writable |= key in self.writes
            self._fold(spans, end, writable)

    def _fold(self, spans, end, writable):
        if len(spans) == 1:
            return
        first = spans[0]
        start = first[1]
        if end - start > 0xFFFFFFFF:
            raise ValueError("folded operand exceeds uint32 byte span")
        parent = Tensor(self.tensors[first].buffer, start, (end - start,), (1,), DataType.UINT8)
        owner = _key(parent)
        for key in spans:
            if key != owner:
                self.views[key] = (owner, key[1] - start, key[2][0])
                del self.tensors[key]
                self.writes.discard(key)
        self.tensors[owner] = parent
        if writable:
            self.writes.add(owner)

    def lower(self, child, inputs, outputs, ids):
        # All Devices share one signature. Only referenced indices enter native Blocks.
        args = TaskArgs()
        indices = {}
        for write, width in ((False, inputs), (True, outputs)):
            keys = [key for key in self.tensors if (key in self.writes) == write]
            for key in keys:
                indices[key] = args.tensor_count()
                args.add_tensor(self.tensors[key], TensorArgType.INOUT if write else TensorArgType.INPUT)
            if width > len(keys):
                # Even an unused INOUT slot must not grant a duplicate write.
                # Blocks never reference padding. Use a read-only alias.
                pad = next((t for k, t in self.tensors.items() if k not in self.writes), None)
                if pad is None:
                    raise ValueError("uneven operator layout needs a read-only padding operand")
                for _ in range(width - len(keys)):
                    args.add_tensor(pad, TensorArgType.INPUT)
        lines, stages = [], []
        edges = {}
        for start, middle, end in self.branches:
            if start < middle < end:
                edges[middle] = (start, 0)
                edges[end] = (middle, end)
        for number, (header, rows) in enumerate(self.stages):
            name = "nullptr"
            if rows:
                name = f"blocks_{child}_{number}"
                lines.append(f"static constexpr Block {name}[] = {{")
                for core, keys, scalars in rows:
                    refs = []
                    for key in keys:
                        parent, offset, length = self.views.get(key, (key, 0, 0))
                        refs.append(_values((indices[parent], offset, length)))
                    refs = "{" + ",".join(refs) + "}"
                    lines.append(f"{{{int(core)}, {refs}, {_values(scalars)}}},")
                lines.append("};")
            stages.append(
                _values((ids[header[0]], *header[1:], *edges.get(number, (number, 0))))[:-1] + ", " + name + "},"
            )
        lines.extend([f"static constexpr Stage stages_{child}[] = {{", *stages, "};"])
        return args, lines


@dataclass
class Submission:
    """A callable and its tensor blueprints belong to exactly one binding."""

    owner: object
    handle: object
    arguments: dict
    retain: tuple
    retired: bool = False

    def validate(self, owner, orch):
        if self.retired or owner is not self.owner or orch._worker is not owner.worker:
            raise ValueError("operator needs a live submission from the same Binding and Worker")

    def launch(self, owner, orch, config, dependencies=()):
        self.validate(owner, orch)
        # A resident producer supplied at prepare time belongs to one Run only.
        # Subsequent launches must supply a fresh producer through launch_into.
        prepared = getattr(owner, "input_dependencies", ())
        if getattr(owner, "deferred_input", False) and not dependencies:
            raise ValueError("operator requires fresh producer dependencies")
        if prepared:
            dependencies = (*dependencies, *prepared)
        for binding in self.retain:
            binding.bind(orch)
        tasks = []
        for dependency in dependencies:
            resolved = dependency.resolve() if isinstance(dependency, LayerStage) else (dependency,)
            for task in resolved:
                if not any(task is prior for prior in tasks):
                    tasks.append(task)
        args = [invocation_args(a, tuple(tasks)) for a in self.arguments.values()]
        handle = orch.submit_next_level_group(self.handle, args, config, workers=list(self.arguments))
        # Failed preparation leaves the producer available for a same-Run retry.
        if prepared:
            owner.input_dependencies = ()
            owner.deferred_input = True
        return (handle,)


@lru_cache(maxsize=32)
def _compile_layout(platform, source):
    """Cache placement and operand indices only. Buffer identities stay in the current binding."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "operator.cpp"
        path.write_text(source)
        return KernelCompiler(platform).compile_orchestration(
            "host_build_graph", str(path), extra_include_dirs=[str(ROOT)], build_dir=directory
        )


class Pipeline:
    compact_views = False

    def __init__(self, devices, program):
        self.program = program
        self.devices = tuple(devices)
        self.chips = [Device() for _ in self.devices]
        self.retain = []
        self.exchange_ids = set()
        self.reads_peers = False
        self.copy = False
        self.fenced = False

    def fork(self):
        self._starts = [len(chip.stages) for chip in self.chips]

    def other(self):
        self._middles = [len(chip.stages) for chip in self.chips]

    def join(self):
        for i, chip in enumerate(self.chips):
            start, middle = self._starts[i], self._middles[i]
            chip.branches.append((start, middle, len(chip.stages)))

    def expert(self, binding, entry, members, *, slot=0, peers=None, writes=(0,)):
        if peers is not None:
            if any(slot is not None for slot in peers.publications):
                raise ValueError("FFN expert peers require direct SRAM access")
            self.retain.append(peers)
        for child, chip in enumerate(self.chips):
            blocks = []
            for rank in members:
                arena = binding.arenas[rank]
                if arena.child != child:
                    continue
                meta = binding.metadata[rank]
                table = meta.tensor() if peers is None else peers.endpoints[child]
                transport = (meta.address + meta.nbytes + 64).tensor(shapes=(32,), dtype=DataType.UINT8)
                blocks.append(
                    (
                        arena.core,
                        (arena.tensor(), meta.tensor(), table, transport),
                        (entry, self.devices[child], slot, binding.capacity),
                    )
                )
            chip.add(entry, blocks, writes=writes, groups=4 if peers is not None else 0)

    def fence(self):
        """Join local producers before a different Device reads or overwrites their SRAM."""
        self.fenced = True
        for chip in self.chips:
            chip.stages.append(((FENCE, 0, 0, 0, 0, 0, 0), []))

    def gather(self, plan):
        if plan.publications or plan.group_base:
            raise ValueError("operator Group requires directly visible SRAM and local Groups 0..3")
        self.retain.extend(plan.bindings)
        for group in plan.gathers:
            self.exchange_ids.add(plan.kernel_id)
            for child, batch in group.items():
                self.chips[child].add(
                    ("gather", plan.kernel_id),
                    [(core, args, (1, self.devices[child], int(plan.local_barriers), 0)) for *args, core in batch],
                    writes=(1,),
                    groups=4 if plan.local_barriers else 0,
                )

    def transfer(self, plan):
        if plan is None:
            return
        if plan.publications:
            raise ValueError("operator transfer needs direct domain SRAM")
        self.retain.append(plan)
        self.reads_peers |= plan.reads_peers
        for group in plan.consumptions:
            self.copy = True
            for child, batch in group.items():
                self.chips[child].add(COPY, [(core, (src, dst), (1,)) for src, dst, core in batch], writes=(1,))

    def register(self, owner, worker, kernels):
        if owner.worker is not worker:
            raise ValueError("cannot register a Binding with a different Worker")
        platform, pto_isa_root = self.program.platform, self.program.pto_isa_root
        ids = _kernel_ids(kernels, self.exchange_ids, fenced=self.fenced, copy=self.copy)
        active = {i: chip for i, chip in enumerate(self.chips) if chip.tensors}
        if not active:
            raise ValueError("operator needs at least one active Device")
        for chip in active.values():
            chip.fold_views(compact=self.compact_views)
        inputs = max(len(c.tensors) - len(c.writes) for c in active.values())
        outputs = max(len(c.writes) for c in active.values())
        signature = [D.IN] * inputs + [D.INOUT] * outputs + [D.SCALAR] * (1 + len(active))
        if len(signature) > 256:
            raise ValueError(f"operator layout exceeds ChipCallable signature capacity: {len(signature)}")
        arguments = {}
        lines = ['#include "operator_tasks.h"', "using namespace dsv41;"]
        for child, chip in active.items():
            args, constants = chip.lower(child, inputs, outputs, ids)
            for scalar in (child, *(self.devices[i] for i in active)):
                args.add_scalar(scalar)
            arguments[child] = args
            lines.extend(constants)
        lines.extend(
            [
                'extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {',
                f"return {{.expected_arg_count = {len(signature)}}}; }}",
                'extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {',
                "switch (args.scalar<unsigned>(0)) {",
            ]
        )
        for i, chip in active.items():
            lines.append(f"case {i}: run(args, stages_{i}, {len(chip.stages)}, {len(active)}); break;")
        lines.append("default: __builtin_trap(); }}")
        source = "\n".join(lines)
        compiler = KernelCompiler(platform)
        children = dict(kernels)
        with tempfile.TemporaryDirectory() as directory:
            binary = _compile_layout(platform, source)
            if self.fenced:
                children[ids[FENCE]] = CoreCallable.build(
                    signature=[],
                    binary=compiler.compile_incore(
                        str(ROOT / "domain_fence.cpp"),
                        core_type="",
                        build_dir=directory,
                        pto_isa_root=pto_isa_root,
                        extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
                    ),
                )
            if self.exchange_ids:
                gather = native.build_core(platform, build_dir=directory, pto_isa_root=pto_isa_root)
                for k in sorted(self.exchange_ids):
                    children[ids["gather", k]] = gather
            if self.copy:
                children[ids[COPY]] = tensor_transfer.build_core(
                    platform, build_dir=directory, pto_isa_root=pto_isa_root
                )
        if len(children) != len(ids):
            raise ValueError("operator kernel ID collision")
        target = ChipCallable.build(
            signature=signature,
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            binary=binary,
            children=list(children.items()),
        )
        return Submission(owner, worker.register(target), arguments, tuple(self.retain))


class LayerPipeline(Pipeline):
    """Compose prepared operator tasks before registering the single native entry."""

    compact_views = True

    def __init__(self, devices, program):
        super().__init__(devices, program)
        self.kernels = {}
        self.ranges = {}
        self.dependencies = []
        self.producer = None

    def append(self, name, plan, kernels, *, dependencies=(), fence=False):
        if self.devices != plan.devices or name in self.ranges or self.kernels.keys() & kernels.keys():
            raise ValueError(f"incompatible native layer stage: {name}")
        # Domain Group 7 is jointly admitted for the lifetime of this graph.
        if any(header[5] == 8 for chip in plan.chips for header, _ in chip.stages):
            raise ValueError(f"{name} cannot reuse the domain fence Group for local work")
        if fence or (self.ranges and plan.reads_peers):
            self.fence()
        self.dependencies.extend(dependencies)
        self.kernels.update(kernels)
        self.retain.extend(plan.retain)
        self.copy |= plan.copy
        self.fenced |= plan.fenced
        self.exchange_ids.update(plan.exchange_ids)
        spans = []
        for chip, source in zip(self.chips, plan.chips):
            start = len(chip.stages)
            chip.stages.extend(source.stages)
            chip.branches.extend(tuple(i + start for i in branch) for branch in source.branches)
            chip.tensors.update(source.tensors)
            chip.writes.update(source.writes)
            spans.append((start, len(chip.stages)))
        self.ranges[name] = tuple(spans)
        self.producer = LayerStage(len(self.ranges) - 1)

    def exchange(self, name, gather):
        plan = Pipeline(self.devices, self.program)
        plan.gather(gather)
        self.append(name, plan, {}, fence=True)
