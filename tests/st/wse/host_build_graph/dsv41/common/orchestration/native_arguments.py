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

from simpler.buffer import BackendKind
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType, get_element_size
from simpler.wse import chip_arg_limits as limits

from ..fixed_global_regions import arguments as argument_snapshot
from ..fixed_global_regions import native_span


class NativeBindings:
    """Describe field views relative to real fixed windows without reading payloads."""

    def __init__(self, worker, device_ids, core_count=30):
        self.worker = worker
        self.devices = tuple(device_ids)
        self.memories = tuple(worker.device_memory(worker_id=i) for i in range(len(self.devices)))
        self.windows = tuple(
            tuple(
                memory.get_base_addr(deviceid=device, coreid=core)
                for device in self.devices
                for core in range(core_count)
            )
            for memory in self.memories
        )
        if (
            not self.devices
            or len(set(self.devices)) != len(self.devices)
            or len(self.windows[0]) > limits.MAX_TENSOR_ARGS
        ):
            raise ValueError("native root requires distinct Devices and a bounded root-window ABI")
        self._cores = core_count
        self._batch = self._tasks = None
        self._homes = ()
        self._writers = frozenset()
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
            if self.devices[view.child] != view.device:
                raise ValueError("native operand Device differs from its Worker child")
            local = self.memories[view.child].get_base_addr(coreid=view.core)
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
        if self._homes or any(self.external) or len(homes) != len(self.devices):
            raise ValueError("one native home per Device must precede retained payloads")
        if any(type(child) is not int or child not in range(len(homes)) for child in writers):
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
                raise ValueError("native home must be the same bounded UINT8 pool on every Device")
            if memory.get_base_addr(coreid=0).identity != self.windows[child][self._cores * child].identity:
                raise ValueError("native Device order differs from Worker child order")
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
        window_slots = frozenset(window_slots)
        if any(type(slot) is not int or slot < 0 for slot in window_slots):
            raise ValueError("resource window slots must be nonnegative integer ABI positions")
        if nested:
            if arguments.worker is not self.worker or arguments.devices != self.devices:
                raise ValueError("nested bindings must share their Worker and selected Devices")
            self._nested[name] = arguments
            for child, value in arguments._allocations.values():
                self._remember(child, value)
            arguments = arguments.arguments()
        arguments = tuple(arguments)
        if len(arguments) != len(self.devices):
            raise ValueError("native binding requires one argument blueprint per Device")
        records = []
        for child, args in enumerate(arguments):
            if any(slot >= args.tensor_count() for slot in window_slots):
                raise ValueError("resource window slot exceeds the declared Tensor ABI")
            if args.tensor_count() > limits.MAX_TENSOR_ARGS or args.scalar_count() > limits.MAX_SCALAR_ARGS:
                raise ValueError("native stage exceeds the Chip argument limit")
            tensors = [
                self._record(child, args, slot, slot in window_slots or (nested and slot < len(self.windows[child])))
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
            nested={name: inner._layout() for name, inner in self._nested.items()},
        )

    def seal(self, batch, *, dependencies=(), reader_children=None):
        """Freeze each real writer, peer and home descriptor together with its manifest."""
        self._planning(batch)
        if any(self.external):
            raise ValueError("sealed native operands require SRAM or the declared home")
        if self._homes:
            domain = range(len(self.devices))
            readers = set(domain if reader_children is None else reader_children)
            if (
                any(type(c) is not int or c not in domain for c in readers)
                or not (readers or self._writers)
                or self._written != self._writers
                or self._read != readers
            ):
                raise ValueError("native root does not cover its actual home readers and writers")
        elif reader_children is not None:
            raise ValueError("reader children require a declared home")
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
            result.append(args)
        return result

    def signature(self):
        count = len(self.windows[0]) + max(map(len, self.external), default=0) + bool(self._homes)
        if count > limits.MAX_TENSOR_ARGS:
            raise ValueError(f"native root-window and retained metadata ABI exceeds {limits.MAX_TENSOR_ARGS} tensors")
        if self._homes or self._tasks is not None:
            directions = [D.INOUT] * self._cores + [D.IN] * (len(self.windows[0]) - self._cores)
            if self._homes:
                directions.append(D.INOUT if self._writers else D.IN)
            return directions
        return [D.INOUT] * count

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
        lines = ["#pragma once", f"namespace {namespace} {{", "using dsv41::orchestration::NativeArguments;"]
        for name, records in self.records.items():
            lines += [
                f"inline std::unique_ptr<NativeArguments> {name}(const ChipTaskArgs &root) {{",
                "switch (rt_wse_device_id()) {",
            ]
            for device, record in zip(self.devices, records, strict=True):
                tensors, scalars = record["tensors"], record["scalars"]
                lines += [f"case {device}: {{", f"auto args = std::make_unique<NativeArguments>({len(tensors)});"]
                words = [len(tensors), len(scalars)]
                for index, tensor in enumerate(tensors):
                    shape = ",".join(f"{v}u" for v in tensor["shapes"])
                    stride = ",".join(f"{v}u" for v in tensor["strides"])
                    if tensor.get("passthrough"):
                        lines.append(
                            f"args->tensor_ref({index}, root, {tensor['window']}, "
                            f"static_cast<TensorArgType>({tensor['tag']}));"
                        )
                    else:
                        lines.append(
                            f"args->tensor({index}, root, {tensor['window']}, {tensor['offset']}ull, "
                            f"static_cast<DataType>({tensor['dtype']}), {{{shape}}}, {{{stride}}}, "
                            f"static_cast<TensorArgType>({tensor['tag']}));"
                        )
                    words += [tensor["window"], tensor["offset"], tensor["dtype"], tensor["tag"], len(tensor["shapes"])]
                    words += tensor["shapes"] + tensor["strides"]
                lines += [f"args->value.add_scalar(0x{v:016x}ull);" for v in scalars]
                signature = 0xCBF29CE484222325
                for word in words + scalars:
                    signature = ((signature ^ word) * 0x100000001B3) & ((1 << 64) - 1)
                lines += [f"args->verify(root, 0x{signature:016x}ull);", "return args;", "}"]
            lines += ['default: throw std::invalid_argument("unbound native Device");', "}", "}"]
        lines += ["}"]
        header = output / "bindings.h"
        header.write_text("\n".join(lines) + "\n")
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return header
