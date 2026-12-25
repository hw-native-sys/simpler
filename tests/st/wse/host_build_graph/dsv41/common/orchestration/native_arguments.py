# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Root-window ABI bindings for already prepared native operator arguments."""

import hashlib
import json
import re
from pathlib import Path
from weakref import WeakKeyDictionary

from simpler.buffer import BackendKind
from simpler.callable_identity import CallableHandle, build_chip_callable_descriptor, compute_callable_hashid
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, DataType, TaskArgs, TensorArgType, get_element_size

from simpler_setup.kernel_compiler import KernelCompiler

from ..fixed_global_regions import arguments as argument_snapshot
from ..fixed_global_regions import native_span
from ..topology import CORES, device_id, physical_core_id

_reusable_callables = WeakKeyDictionary()


class StageViews:
    """Unbounded L2 orchestration-internal view blueprint; never a ChipTaskArgs."""

    def __init__(self):
        self._tensors = []
        self._tags = []
        self._transfers = []
        self._scalars = []

    def add_tensor(self, tensor, tag, transfer=None):
        self._tensors.append(tensor)
        self._tags.append(tag)
        self._transfers.append(transfer)

    def add_scalar(self, *values):
        for value in values:
            self._scalars.append(int(value))

    def tensor_count(self):
        return len(self._tensors)

    def scalar_count(self):
        return len(self._scalars)

    def tensor(self, index):
        return self._tensors[index]

    def tag(self, index):
        return self._tags[index]

    def transfer(self, index):
        return self._transfers[index]

    def scalar(self, index):
        return self._scalars[index]


class NativeBindings:
    """Describe field views relative to real fixed windows without reading payloads."""

    def __init__(self, worker, device_ids=None, core_count=CORES, *, core_ids=None, reader_core_ids=()):
        self.worker = worker
        self.device_id = device_id(worker, device_ids)
        self.devices = (self.device_id,)
        writers = tuple(physical_core_id(owner) for owner in range(core_count)) if core_ids is None else tuple(core_ids)
        cores = (*writers, *reader_core_ids)
        if not writers or len(set(cores)) != len(cores):
            raise ValueError("native bindings require distinct physical Cores on one Device")
        core_count = len(writers)
        self.memories = (worker.device_memory(),)
        self.windows = tuple(
            tuple(memory.get_base_addr(deviceid=device, coreid=core) for device in self.devices for core in cores)
            for memory in self.memories
        )
        if not self.devices or len(set(self.devices)) != len(self.devices) or not 0 < len(self.windows[0]) <= 256:
            raise ValueError("native root requires one selected Device and a bounded root-window ABI")
        self._cores = core_count
        self._core_ids = tuple(cores)
        self._batch = self._tasks = None
        self._callable_hashids = set()
        self._homes = ()
        self._writers = frozenset()
        self._root_scalars = ()
        self._read, self._written = set(), set()
        self._fixed, self._allocations = {}, {}
        self._plans, self._nested = {}, {}
        self._retired = False
        self.records = {}
        self.external = [[] for _ in self.devices]

    @property
    def allocation_tensors(self):
        """Return an original Tensor from each referenced SRAM suballocation, including nested fields."""
        return tuple(tensor for _, tensor in self._allocations.values())

    def _remember(self, child, value):
        if child != 0:
            raise ValueError("native SRAM allocations belong to the single selected Device")
        identity = value.buffer.identity
        if identity in self._allocations and self._allocations[identity][1].buffer != value.buffer:
            raise ValueError("conflicting native SRAM allocation descriptors")
        self._allocations.setdefault(identity, (child, value))

    def _planning(self, batch):
        if self._tasks is not None or self._retired:
            raise ValueError("native bindings are already sealed or retired")
        if batch.worker is not self.worker or (self._batch is not None and self._batch is not batch):
            raise ValueError("native bindings require the original Worker and SRAM batch")
        if self._batch is None:
            batch.callback(self._retire)
            self._batch = batch

    def _retire(self):
        self._retired = True

    def bind_operands(self, batch, operands):
        """Keep the active batch's own fixed fields without borrowing their windows."""
        self._planning(batch)
        for view in operands:
            batch.indirect_input(view)
            if view.child != 0 or self.devices[0] != view.device:
                raise ValueError("native operand must belong to the selected Device")
            local = self.memories[0].get_base_addr(coreid=view.core)
            if view.window.identity != local.identity or view.window.base != local.base:
                raise ValueError("native operand uses another Core window")
            if view.tensor.buffer.identity == local.identity:
                self._fixed.setdefault(local.identity, []).append(view)
            else:
                self._remember(view.child, view.tensor)

    def bind_home(self, batch, home_tensors, *, writer_children):
        """Declare the exact home view of one shared pool per child."""
        self._planning(batch)
        homes = tuple(home_tensors)
        writers = frozenset(writer_children)
        if self._homes or any(self.external) or len(homes) != 1:
            raise ValueError("one native home must precede retained payloads")
        if any(type(child) is not int or child != 0 for child in writers):
            raise ValueError("invalid native home writers")
        for child, (memory, tensor) in enumerate(zip(self.memories, homes, strict=True)):
            home = memory.get_base_addr(memory="global")
            if (
                not tensor.shapes
                or min(tensor.shapes) <= 0
                or tensor.shapes != homes[0].shapes
                or tensor.byte_offset != homes[0].byte_offset
                or tensor != (home + tensor.byte_offset).tensor(tensor.shapes, DataType.UINT8)
            ):
                raise ValueError("native home must be the bounded UINT8 pool on the selected Device")
        self._homes, self._writers = homes, writers

    def _admit_sram(self, child, value, window, tag):
        address, extent = native_span(value)
        if value.buffer.identity == window.identity and self._batch is not None:
            if not any(
                view.tensor.buffer == value.buffer
                and (view.contiguous or view.tensor == value)
                and view.base <= address
                and address + extent <= view.base + view.span
                and (tag == TensorArgType.INPUT or view.address is not None)
                for view in self._fixed.get(window.identity, ())
            ):
                raise ValueError("native fixed field lacks its actual SRAM batch operand")
            return
        self.memories[child].bind_input(
            value, shape=tuple(value.shapes), dtype=DataType(value.dtype), strides=tuple(value.strides)
        )
        if value.buffer.identity != window.identity:
            self._remember(child, value)

    def _record(self, child, args, slot, carrier):
        value, tag = args.tensor(slot), args.tag(slot)
        count = len(self.windows[child])
        field = dict(dtype=int(value.dtype), tag=tag.value, shapes=list(value.shapes), strides=list(value.strides))
        if value.buffer.backend_kind != BackendKind.VMM_WINDOW:
            if carrier or self._homes:
                raise ValueError("resource window slots require registered VMM windows")
            extra = self.external[child]
            position = next((i for i, (v, _) in enumerate(extra) if v == value), None)
            if position is None:
                position = len(extra)
                extra.append((value, args.transfer(slot)))
            return dict(field, window=count + position, offset=0, passthrough=True)
        if self._homes and value == self._homes[child]:
            if carrier or tag not in (TensorArgType.INPUT, TensorArgType.INOUT):
                raise ValueError("invalid home operand or direction")
            if tag == TensorArgType.INOUT:
                if child not in self._writers or child in self._written:
                    raise ValueError("native home writer differs from the declared owner")
                self._written.add(child)
            else:
                self._read.add(child)
            return dict(field, window=count, offset=0, passthrough=True)
        address, extent = native_span(value)
        if (
            not value.shapes
            or min(value.shapes) <= 0
            or min(value.strides) <= 0
            or extent <= 0
            or value.byte_offset + extent > value.buffer.nbytes
            or address % get_element_size(value.dtype)
        ):
            raise ValueError("invalid native Tensor shape or stride")
        matches = [
            index
            for index, window in enumerate(self.windows[child])
            if window.base <= address and extent <= window.nbytes - (address - window.base)
        ]
        if len(matches) != 1:
            raise ValueError("native field must belong to one admitted physical root window")
        index = matches[0]
        window = self.windows[child][index]
        if carrier:
            if value != self._window_tensor(window):
                raise ValueError("VMM carrier must name the actual registered root window")
            field["carrier"] = True
        else:
            self._admit_sram(child, value, window, tag)
        return dict(field, window=index, offset=address - window.base)

    def add(self, name, arguments, *, window_slots=()):
        if self._tasks is not None or self._retired:
            raise ValueError("cannot change sealed native bindings")
        if not re.fullmatch(r"[a-zA-Z_]\w*", name) or name in self.records:
            raise ValueError("native binding requires a unique C++ identifier")
        nested = isinstance(arguments, NativeBindings)
        carriers = tuple(0 for _ in self.devices)
        window_slots = frozenset(window_slots)
        if any(type(slot) is not int or slot < 0 for slot in window_slots):
            raise ValueError("resource window slots must be nonnegative integer ABI positions")
        if nested:
            if arguments.worker is not self.worker or arguments.devices != self.devices:
                raise ValueError("nested bindings must share their Worker and selected Device")
            self._nested[name] = arguments
            carriers = tuple(map(len, arguments.windows))
            for child, value in arguments._allocations.values():
                self._remember(child, value)
            arguments = arguments.arguments()
        if isinstance(arguments, (StageViews, TaskArgs)):
            arguments = (arguments,)
        else:
            arguments = tuple(arguments)
        if len(arguments) != 1:
            raise ValueError("native binding requires one argument blueprint for the selected Device")
        records = []
        for child, args in enumerate(arguments):
            if any(slot >= args.tensor_count() for slot in window_slots):
                raise ValueError("resource window slot exceeds the declared Tensor ABI")
            tensors = [
                self._record(child, args, slot, slot in window_slots or slot < carriers[child])
                for slot in range(args.tensor_count())
            ]
            records.append(dict(tensors=tensors, scalars=[int(args.scalar(i)) for i in range(args.scalar_count())]))
        self.records[name] = records
        self._plans[name] = (arguments, tuple(argument_snapshot(args) for args in arguments), self._digest(records))
        return self

    @staticmethod
    def _digest(records):
        return hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).digest()

    def _check_plans(self):
        if self._plans.keys() != self.records.keys():
            raise ValueError("native stage roster changed after preparation")
        for name, (calls, original, digest) in self._plans.items():
            if self._tasks is None and self._digest(self.records[name]) != digest:
                raise ValueError(f"native stage {name} layout changed after preparation")
            if tuple(argument_snapshot(args) for args in calls) != original:
                raise ValueError(f"native stage {name} arguments changed after preparation")
        for inner in self._nested.values():
            inner._check_plans()

    def _layout(self):
        return dict(
            devices=self.devices,
            records=self.records,
            writers=sorted(self._writers),
            root_scalars=list(self._root_scalars),
            nested={name: inner._layout() for name, inner in self._nested.items()},
        )

    def seal(self, batch, *, dependencies=(), reader_children=None):
        """Freeze each real writer, peer and home descriptor together with its manifest."""
        self._planning(batch)
        if any(self.external):
            raise ValueError("sealed native operands require SRAM or the declared home")
        if self._homes:
            readers = {0} if reader_children is None else set(reader_children)
            if (
                any(type(c) is not int or c != 0 for c in readers)
                or not (readers or self._writers)
                or self._written != self._writers
                or self._read != readers
            ):
                raise ValueError("native root does not cover its actual home readers and writers")
        elif reader_children is not None:
            raise ValueError("reader selection requires a declared home")
        self._check_plans()
        rows = []
        for child, windows in enumerate(self.windows):
            # A single callable signature requires the local writer windows first on every child.
            order = sorted(range(len(windows)), key=lambda i: i // self._cores != child)
            slots = {old: new for new, old in enumerate(order)}
            for stages in self.records.values():
                for field in stages[child]["tensors"]:
                    if field.get("passthrough"):
                        continue
                    index = field["window"] = slots[field["window"]]
                    if field.get("carrier"):
                        field["tag"] = (TensorArgType.INOUT if index < self._cores else TensorArgType.INPUT).value
                    elif index >= self._cores and field["tag"] != TensorArgType.INPUT.value:
                        raise ValueError("native peer payload must be read-only")
            rows.append(tuple(windows[i] for i in order))
        self.windows = tuple(rows)
        tasks = tuple(self._pack(sealed=True))
        dependencies = tuple(dependencies)
        for args in tasks:
            if dependencies:
                args.add_dep(*dependencies)
        self._tasks = tasks
        self._snapshot = tuple(argument_snapshot(args) for args in tasks)
        self._manifest = self._digest(self._layout())
        return tasks

    def require_live(self, batch, tasks):
        """Check the original invocation at arm time, before any cache update begins."""
        if (
            self._retired
            or batch is not self._batch
            or batch.worker is not self.worker
            or tasks is not self._tasks
            or not tasks
        ):
            raise ValueError("native root requires its original live SRAM batch and arguments")
        if self._snapshot != tuple(argument_snapshot(args) for args in tasks):
            raise ValueError("native root arguments changed after sealing")
        self._check_plans()
        if self._manifest != self._digest(self._layout()):
            raise ValueError("native root layout changed after sealing")
        for child, value in self._allocations.values():
            self.memories[child].bind_input(
                value, shape=tuple(value.shapes), dtype=DataType(value.dtype), strides=tuple(value.strides)
            )

    @staticmethod
    def _window_tensor(window):
        size = window.nbytes
        if size <= 0xFFFFFFFF:
            shape = (size,)
        elif size % 4096 == 0 and size // 4096 <= 0xFFFFFFFF:
            shape = (size // 4096, 4096)
        else:
            raise ValueError("native root window exceeds the representable contiguous byte shape")
        return window.tensor(shape, DataType.UINT8)

    def arguments(self):
        if self._retired:
            raise ValueError("native binding has retired")
        if self._homes and self._tasks is None:
            raise ValueError("native home arguments require a sealed binding")
        return self._tasks if self._tasks is not None else self._pack()

    def _pack(self, *, sealed=False):
        result = []
        for child, windows in enumerate(self.windows):
            args = TaskArgs()
            for index, window in enumerate(windows):
                reader = sealed and index >= self._cores
                args.add_tensor(self._window_tensor(window), TensorArgType.INPUT if reader else TensorArgType.INOUT)
            if self._homes:
                direction = TensorArgType.INOUT if child in self._writers else TensorArgType.INPUT
                args.add_tensor(self._homes[child], direction)
            for value, transfer in self.external[child]:
                args.add_tensor(value, TensorArgType.INOUT, transfer=transfer)
            for _ in range(max(map(len, self.external), default=0) - len(self.external[child])):
                args.add_tensor(self._window_tensor(windows[0]), TensorArgType.INOUT)
            for scalar in self._root_scalars:
                args.add_scalar(scalar)
            result.append(args)
        return result

    def set_root_scalars(self, scalars):
        if self._tasks is not None or self._retired:
            raise ValueError("cannot change sealed native root scalars")
        values = tuple(int(value) for value in scalars)
        if len(values) > 128:
            raise ValueError("native root scalar ABI exceeds 128 values")
        self._root_scalars = values
        return self

    def signature(self):
        count = len(self.windows[0]) + max(map(len, self.external), default=0) + bool(self._homes)
        if count + len(self._root_scalars) > 256 or len(self._root_scalars) > 128:
            raise ValueError("native root-window and retained metadata ABI exceeds 256 tensors")
        if self._homes or self._tasks is not None:
            directions = [D.INOUT] * self._cores + [D.IN] * (len(self.windows[0]) - self._cores)
            if self._homes:
                directions.append(D.INOUT if self._writers else D.IN)
            return directions + [D.SCALAR] * len(self._root_scalars)
        return [D.INOUT] * count + [D.SCALAR] * len(self._root_scalars)

    def _callable_layout(self, entry):
        return entry, self._digest(self._layout()), self._core_ids, tuple(self.signature())

    def build_callable(self, binary, children, *, reusable_for=None):
        """Record the compiled callable that can interpret this binding's root arguments."""
        target = ChipCallable.build(
            signature=self.signature(),
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            binary=binary,
            children=children,
        )
        descriptor = build_chip_callable_descriptor(target=target, platform="wsesim", runtime="host_build_graph")
        hashid = compute_callable_hashid(descriptor)
        self._callable_hashids.add(hashid)
        if reusable_for is not None:
            entries = _reusable_callables.setdefault(self.worker, {})
            entries.setdefault(hashid, set()).add(self._callable_layout(reusable_for))
        return target

    def require_callable(self, handle, *, reusable_for=None):
        if (
            not isinstance(handle, CallableHandle)
            or handle.kind != "CHIP_CALLABLE"
            or handle.target_namespace != "LOCAL_CHIP"
            or handle.digest.hex() != handle.hashid.removeprefix("sha256:")
        ):
            raise ValueError("Chip callable does not match the compiled DSv4.1 SRAM binding")
        if handle.hashid in self._callable_hashids:
            return
        layouts = _reusable_callables.get(self.worker, {}).get(handle.hashid, ())
        if reusable_for is None or self._callable_layout(reusable_for) not in layouts:
            raise ValueError("Chip callable does not match the compiled DSv4.1 SRAM binding")

    def compile_callable(
        self, platform, source, build_dir, children, *, namespace="native_bindings", reusable_for=None
    ):
        header = self.generate(build_dir, namespace=namespace)
        binary = KernelCompiler(platform).compile_orchestration(
            "host_build_graph", str(source), build_dir=str(header.parent), extra_include_dirs=[str(header.parent)]
        )
        return self.build_callable(binary, children, reusable_for=reusable_for)

    def generate(self, build_dir, namespace="native_bindings"):
        if not re.fullmatch(r"[a-zA-Z_]\w*(?:::[a-zA-Z_]\w*)*", namespace):
            raise ValueError("invalid native binding namespace")
        if self._homes and self._tasks is None:
            raise ValueError("native home bindings must be sealed before compilation")
        layout = self._layout()
        if self._tasks is not None and (self._retired or self._manifest != self._digest(layout)):
            raise ValueError("cannot compile stale native arguments")
        manifest = dict(layout, namespace=namespace)
        output = Path(build_dir) / ("bindings-" + self._digest(manifest).hex())
        output.mkdir(parents=True, exist_ok=True)
        lines = [
            "#pragma once",
            f"namespace {namespace} {{",
            "using dsv41::orchestration::RootView;",
            "using dsv41::orchestration::ViewDesc;",
        ]
        for name, records in self.records.items():
            lines += [
                "template <class Args>",
                f"inline std::unique_ptr<RootView> {name}(const Args &root) {{",
                "switch (rt_wse_device_id()) {",
            ]
            for device, record in zip(self.devices, records, strict=True):
                tensors, scalars = record["tensors"], record["scalars"]
                lines.append(f"case {device}: {{")
                if tensors:
                    lines.append("static const ViewDesc descs[] = {")
                    for tensor in tensors:
                        shape = ", ".join(f"{v}u" for v in tensor["shapes"] + [0] * (5 - len(tensor["shapes"])))
                        stride = ", ".join(f"{v}u" for v in tensor["strides"] + [0] * (5 - len(tensor["strides"])))
                        kind = "1u" if tensor.get("passthrough") else "0u"
                        lines.append(
                            "{" + f"{kind}, {tensor['window']}u, {tensor['offset']}ull, "
                            f"static_cast<DataType>({tensor['dtype']}), static_cast<TensorArgType>({tensor['tag']}), "
                            f"{len(tensor['shapes'])}u, {{{shape}}}, {{{stride}}}" + "},"
                        )
                    lines.append("};")
                else:
                    lines.append("static const ViewDesc *const descs = nullptr;")
                if scalars:
                    scalar_words = ", ".join(f"0x{v:016x}ull" for v in scalars)
                    lines.append(f"static const uint64_t scalars[] = {{{scalar_words}}};")
                else:
                    lines.append("static const uint64_t *const scalars = nullptr;")
                lines += [
                    f"return std::make_unique<RootView>(root, descs, {len(tensors)}u, scalars, {len(scalars)}u);",
                    "}",
                ]
            lines += ['default: throw std::invalid_argument("unbound native Device");', "}", "}"]
        lines += ["}"]
        header = output / "bindings.h"
        header.write_text("\n".join(lines) + "\n")
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return header
