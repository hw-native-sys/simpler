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
from simpler.callable_identity import build_chip_callable_descriptor, compute_callable_hashid
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, DataType, TaskArgs, TensorArgType, get_element_size
from simpler.wse.chip_arg_limits import MAX_SCALAR_ARGS, MAX_SIGNATURE_ARGS, MAX_TENSOR_ARGS

from simpler_setup.kernel_compiler import KernelCompiler

from ..fixed_global_regions import arguments as argument_snapshot
from ..fixed_global_regions import native_span
from ..host_binding import window_tensor
from ..topology import CORES, device_id, physical_core_id

_ROOT_TENSOR_LIMIT = min(MAX_TENSOR_ARGS, MAX_SIGNATURE_ARGS)


class NativeBindings:
    """Describe field views relative to real fixed windows without reading payloads."""

    def __init__(self, worker, device_ids=None, core_count=CORES, *, core_ids=None, reader_core_ids=()):
        self.worker = worker
        self.device_id = device_id(worker, device_ids)
        writers = tuple(physical_core_id(owner) for owner in range(core_count)) if core_ids is None else tuple(core_ids)
        cores = (*writers, *reader_core_ids)
        if not writers or len(set(cores)) != len(cores):
            raise ValueError("native bindings require distinct physical Cores on one Device")
        core_count = len(writers)
        self.memory = worker.device_memory()
        self.windows = tuple(self.memory.get_base_addr(deviceid=self.device_id, coreid=core) for core in cores)
        if not 0 < len(self.windows) <= _ROOT_TENSOR_LIMIT:
            raise ValueError("native root requires one selected Device and a bounded root-window ABI")
        self._cores = core_count
        self._core_ids = tuple(cores)
        self._batch = self.root_args = None
        self._callable_hashid = None
        self.home = None
        self.writes_home = False
        self._read = self._written = False
        self._fixed, self._allocations = {}, {}
        self._plans, self._nested = {}, {}
        self._retired = False
        self.records = {}
        self.external = []

    @property
    def allocation_tensors(self):
        """Return an original Tensor from each referenced SRAM suballocation, including nested fields."""
        return tuple(self._allocations.values())

    def _remember(self, value):
        identity = value.buffer.identity
        if identity in self._allocations and self._allocations[identity].buffer != value.buffer:
            raise ValueError("conflicting native SRAM allocation descriptors")
        self._allocations.setdefault(identity, value)

    def _planning(self, batch):
        if self.root_args is not None or self._retired:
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
            if view.child != 0 or self.device_id != view.device:
                raise ValueError("native operand must belong to the selected Device")
            local = self.memory.get_base_addr(coreid=view.core)
            if view.window.identity != local.identity or view.window.base != local.base:
                raise ValueError("native operand uses another Core window")
            if view.tensor.buffer.identity == local.identity:
                self._fixed.setdefault(local.identity, []).append(view)
            else:
                self._remember(view.tensor)

    def bind_home(self, batch, home_tensors, *, writer_children):
        """Declare the exact home view of the shared Device pool."""
        self._planning(batch)
        homes = tuple(home_tensors)
        writers = frozenset(writer_children)
        if self.home is not None or self.external or len(homes) != 1:
            raise ValueError("one native home must precede retained payloads")
        if any(type(child) is not int or child != 0 for child in writers):
            raise ValueError("invalid native home writers")
        (tensor,) = homes
        home = self.memory.get_base_addr(memory="global")
        if (
            not tensor.shapes
            or min(tensor.shapes) <= 0
            or tensor != (home + tensor.byte_offset).tensor(tensor.shapes, DataType.UINT8)
        ):
            raise ValueError("native home must be the bounded UINT8 pool on the selected Device")
        self.home, self.writes_home = tensor, bool(writers)

    def _admit_sram(self, value, window, tag):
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
        self.memory.bind_input(
            value, shape=tuple(value.shapes), dtype=DataType(value.dtype), strides=tuple(value.strides)
        )
        if value.buffer.identity != window.identity:
            self._remember(value)

    def _record(self, args, slot, carrier):
        value, tag = args.tensor(slot), args.tag(slot)
        count = len(self.windows)
        field = dict(dtype=int(value.dtype), tag=tag.value, shapes=list(value.shapes), strides=list(value.strides))
        if value.buffer.backend_kind != BackendKind.VMM_WINDOW:
            if carrier or self.home is not None:
                raise ValueError("resource window slots require registered VMM windows")
            extra = self.external
            position = next((i for i, (v, _) in enumerate(extra) if v == value), None)
            if position is None:
                position = len(extra)
                extra.append((value, args.transfer(slot)))
            return dict(field, window=count + position, offset=0, passthrough=True)
        if self.home is not None and value == self.home:
            if carrier or tag not in (TensorArgType.INPUT, TensorArgType.INOUT):
                raise ValueError("invalid home operand or direction")
            if tag == TensorArgType.INOUT:
                if not self.writes_home or self._written:
                    raise ValueError("native home writer differs from the declared owner")
                self._written = True
            else:
                self._read = True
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
            for index, window in enumerate(self.windows)
            if window.base <= address and extent <= window.nbytes - (address - window.base)
        ]
        if len(matches) != 1:
            raise ValueError("native field must belong to one admitted physical root window")
        index = matches[0]
        window = self.windows[index]
        if carrier:
            if value != window_tensor(window):
                raise ValueError("VMM carrier must name the actual registered root window")
            field["carrier"] = True
        else:
            self._admit_sram(value, window, tag)
        return dict(field, window=index, offset=address - window.base)

    def add(self, name, arguments, *, window_slots=()):
        if self.root_args is not None or self._retired:
            raise ValueError("cannot change sealed native bindings")
        if not re.fullmatch(r"[a-zA-Z_]\w*", name) or name in self.records:
            raise ValueError("native binding requires a unique C++ identifier")
        nested = isinstance(arguments, NativeBindings)
        carriers = 0
        window_slots = frozenset(window_slots)
        if any(type(slot) is not int or slot < 0 for slot in window_slots):
            raise ValueError("resource window slots must be nonnegative integer ABI positions")
        if nested:
            if arguments.worker is not self.worker or arguments.device_id != self.device_id:
                raise ValueError("nested bindings must share their Worker and selected Device")
            self._nested[name] = arguments
            carriers = len(arguments.windows)
            for value in arguments._allocations.values():
                self._remember(value)
            arguments = arguments.arguments()
        if isinstance(arguments, TaskArgs):
            arguments = (arguments,)
        else:
            arguments = tuple(arguments)
        if len(arguments) != 1:
            raise ValueError("native binding requires one argument blueprint for the selected Device")
        (args,) = arguments
        if any(slot >= args.tensor_count() for slot in window_slots):
            raise ValueError("resource window slot exceeds the declared Tensor ABI")
        if (
            args.tensor_count() > MAX_TENSOR_ARGS
            or args.scalar_count() > MAX_SCALAR_ARGS
            or args.tensor_count() + args.scalar_count() > MAX_SIGNATURE_ARGS
        ):
            raise ValueError("native stage exceeds the Chip argument limit")
        tensors = [
            self._record(args, slot, slot in window_slots or slot < carriers) for slot in range(args.tensor_count())
        ]
        record = dict(tensors=tensors, scalars=[int(args.scalar(i)) for i in range(args.scalar_count())])
        self.records[name] = record
        self._plans[name] = (args, argument_snapshot(args), self._digest(record))
        return self

    @staticmethod
    def _digest(records):
        return hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).digest()

    def _check_plans(self):
        if self._plans.keys() != self.records.keys():
            raise ValueError("native stage roster changed after preparation")
        for name, (calls, original, digest) in self._plans.items():
            if self.root_args is None and self._digest(self.records[name]) != digest:
                raise ValueError(f"native stage {name} layout changed after preparation")
            if argument_snapshot(calls) != original:
                raise ValueError(f"native stage {name} arguments changed after preparation")
        for inner in self._nested.values():
            inner._check_plans()

    def _layout(self):
        return dict(
            device=self.device_id,
            cores=self._core_ids,
            records=self.records,
            writers=self.writes_home,
            nested={name: inner._layout() for name, inner in self._nested.items()},
        )

    def seal(self, batch, *, dependencies=(), reader_children=None):
        """Freeze each real writer, peer and home descriptor together with its manifest."""
        self._planning(batch)
        if self.external:
            raise ValueError("sealed native operands require SRAM or the declared home")
        if self.home is not None:
            readers = {0} if reader_children is None else set(reader_children)
            if (
                any(type(c) is not int or c != 0 for c in readers)
                or not (readers or self.writes_home)
                or self._written != self.writes_home
                or self._read != bool(readers)
            ):
                raise ValueError("native root does not cover its actual home readers and writers")
        elif reader_children is not None:
            raise ValueError("reader selection requires a declared home")
        self._check_plans()
        for stage in self.records.values():
            for field in stage["tensors"]:
                if field.get("passthrough"):
                    continue
                reader = field["window"] >= self._cores
                if field.get("carrier"):
                    field["tag"] = (TensorArgType.INPUT if reader else TensorArgType.INOUT).value
                elif reader and field["tag"] != TensorArgType.INPUT.value:
                    raise ValueError("native peer payload must be read-only")
        root = self._pack(sealed=True)
        dependencies = tuple(dependencies)
        if dependencies:
            root.add_dep(*dependencies)
        self.root_args = root
        self._snapshot = argument_snapshot(root)
        self._manifest = self._digest(self._layout())
        return (root,)

    def require_live(self, batch, tasks):
        """Check the original invocation at arm time, before any cache update begins."""
        if (
            self._retired
            or batch is not self._batch
            or batch.worker is not self.worker
            or self.root_args is None
            or len(tasks) != 1
            or tasks[0] is not self.root_args
        ):
            raise ValueError("native root requires its original live SRAM batch and arguments")
        if self._snapshot != argument_snapshot(self.root_args):
            raise ValueError("native root arguments changed after sealing")
        self._check_plans()
        if self._manifest != self._digest(self._layout()):
            raise ValueError("native root layout changed after sealing")
        for value in self._allocations.values():
            self.memory.bind_input(
                value, shape=tuple(value.shapes), dtype=DataType(value.dtype), strides=tuple(value.strides)
            )

    def arguments(self):
        if self._retired:
            raise ValueError("native binding has retired")
        if self.home is not None and self.root_args is None:
            raise ValueError("native home arguments require a sealed binding")
        return (self.root_args if self.root_args is not None else self._pack(),)

    def _pack(self, *, sealed=False):
        args = TaskArgs()
        for index, window in enumerate(self.windows):
            reader = sealed and index >= self._cores
            args.add_tensor(window_tensor(window), TensorArgType.INPUT if reader else TensorArgType.INOUT)
        if self.home is not None:
            args.add_tensor(self.home, TensorArgType.INOUT if self.writes_home else TensorArgType.INPUT)
        for value, transfer in self.external:
            args.add_tensor(value, TensorArgType.INOUT, transfer=transfer)
        return args

    def signature(self):
        count = len(self.windows) + len(self.external) + int(self.home is not None)
        if count > _ROOT_TENSOR_LIMIT:
            raise ValueError(f"native root-window and retained metadata ABI exceeds {_ROOT_TENSOR_LIMIT} tensors")
        if self.home is not None or self.root_args is not None:
            directions = [D.INOUT] * self._cores + [D.IN] * (len(self.windows) - self._cores)
            if self.home is not None:
                directions.append(D.INOUT if self.writes_home else D.IN)
            return directions
        return [D.INOUT] * count

    def build_callable(self, binary, children, *, platform="wsesim"):
        """Record the compiled callable that can interpret this binding's root arguments."""
        target = ChipCallable.build(
            platform=platform,
            signature=self.signature(),
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            binary=binary,
            children=children,
        )
        descriptor = build_chip_callable_descriptor(target=target, platform=platform, runtime="host_build_graph")
        self._callable_hashid = compute_callable_hashid(descriptor)
        return target

    def require_callable(self, handle, *, compiled_for=None):
        source = self if compiled_for is None else compiled_for
        if getattr(handle, "hashid", None) != source._callable_hashid or source._callable_hashid is None:
            raise ValueError("Chip callable does not match the compiled DSv4.1 SRAM binding")
        if source is not self and (self._manifest != source._manifest or self.signature() != source.signature()):
            raise ValueError("Chip callable does not match the prepared DSv4.1 layout")

    def compile_callable(self, platform, source, build_dir, children, *, namespace="native_bindings"):
        header = self.generate(build_dir, namespace=namespace)
        binary = KernelCompiler(platform).compile_orchestration(
            "host_build_graph", str(source), build_dir=str(header.parent), extra_include_dirs=[str(header.parent)]
        )
        return self.build_callable(binary, children, platform=platform)

    def generate(self, build_dir, namespace="native_bindings", *, bind_record=None):
        """Validate the original binding before mapping fields into an enclosing entry."""
        if not re.fullmatch(r"[a-zA-Z_]\w*(?:::[a-zA-Z_]\w*)*", namespace):
            raise ValueError("invalid native binding namespace")
        if self.home is not None and self.root_args is None:
            raise ValueError("native home bindings must be sealed before compilation")
        layout = self._layout()
        if self.root_args is not None and (self._retired or self._manifest != self._digest(layout)):
            raise ValueError("cannot compile stale native arguments")
        if bind_record is not None:
            layout["records"] = {name: bind_record(name, record) for name, record in self.records.items()}
        manifest = dict(layout, namespace=namespace)
        output = Path(build_dir) / ("bindings-" + self._digest(manifest).hex())
        output.mkdir(parents=True, exist_ok=True)
        lines = ["#pragma once", f"namespace {namespace} {{", "using dsv41::orchestration::NativeArguments;"]
        for name, record in layout["records"].items():
            tensors, scalars = record["tensors"], record["scalars"]
            lines += [
                f"inline std::unique_ptr<NativeArguments> {name}(const ChipTaskArgs &root) {{",
                f'if (rt_wse_device_id() != {self.device_id}) throw std::invalid_argument("unbound native Device");',
                f"auto args = std::make_unique<NativeArguments>({len(tensors)});",
            ]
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
        lines += ["}"]
        header = output / "bindings.h"
        header.write_text("\n".join(lines) + "\n")
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return header
