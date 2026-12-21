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
from simpler.task_interface import DataType, TaskArgs, TensorArgType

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
            + (self.memories[0].get_base_addr(memory="global"),)
            for memory in self.memories
        )
        if not self.devices or len(set(self.devices)) != len(self.devices) or len(self.windows[0]) > 256:
            raise ValueError("native root requires distinct Devices and a bounded root-window ABI")
        self.records = {}
        self.external = [[] for _ in self.devices]

    def add(self, name, arguments, *, window_slots=()):
        if not re.fullmatch(r"[a-zA-Z_]\w*", name) or name in self.records:
            raise ValueError("native binding requires a unique C++ identifier")
        nested = isinstance(arguments, NativeBindings)
        window_slots = frozenset(window_slots)
        if any(type(slot) is not int or slot < 0 for slot in window_slots):
            raise ValueError("resource window slots must be nonnegative integer ABI positions")
        if nested:
            if arguments.worker is not self.worker or arguments.devices != self.devices:
                raise ValueError("nested bindings must share their Worker and selected Devices")
            arguments = arguments.arguments()
        arguments = tuple(arguments)
        if len(arguments) != len(self.devices):
            raise ValueError("native binding requires one argument blueprint per Device")
        records = []
        for child, args in enumerate(arguments):
            if any(slot >= args.tensor_count() for slot in window_slots):
                raise ValueError("resource window slot exceeds the declared Tensor ABI")
            tensors = []
            for slot in range(args.tensor_count()):
                value = args.tensor(slot)
                resource_window = nested or slot in window_slots
                if value.buffer.backend_kind != BackendKind.VMM_WINDOW:
                    if slot in window_slots:
                        raise ValueError("resource window slots require registered VMM windows")
                    extra = self.external[child]
                    position = next(
                        (
                            i
                            for i, (v, _) in enumerate(extra)
                            if v.buffer == value.buffer
                            and v.byte_offset == value.byte_offset
                            and v.shapes == value.shapes
                            and v.strides == value.strides
                            and v.dtype == value.dtype
                        ),
                        None,
                    )
                    if position is None:
                        position = len(extra)
                        extra.append((value, args.transfer(slot)))
                    tensors.append(
                        dict(
                            window=len(self.windows[child]) + position,
                            offset=0,
                            dtype=int(value.dtype),
                            tag=args.tag(slot).value,
                            shapes=list(value.shapes),
                            strides=list(value.strides),
                            passthrough=True,
                        )
                    )
                    continue
                if not resource_window:
                    self.memories[child].bind_input(
                        value, shape=tuple(value.shapes), dtype=DataType(value.dtype), strides=tuple(value.strides)
                    )
                address, extent = native_span(value)
                matches = [
                    index
                    for index, window in enumerate(self.windows[child])
                    if window.base <= address and extent <= window.nbytes - (address - window.base)
                ]
                if len(matches) != 1:
                    raise ValueError("native field must belong to one admitted physical root window")
                index = matches[0]
                if resource_window:
                    resource = self._window_tensor(self.windows[child][index])
                    if (
                        value.buffer != resource.buffer
                        or value.byte_offset != resource.byte_offset
                        or value.shapes != resource.shapes
                        or value.strides != resource.strides
                        or value.dtype != resource.dtype
                    ):
                        raise ValueError("VMM carrier must name the actual registered root window")
                tensors.append(
                    dict(
                        window=index,
                        offset=address - self.windows[child][index].base,
                        dtype=int(value.dtype),
                        tag=args.tag(slot).value,
                        shapes=list(value.shapes),
                        strides=list(value.strides),
                    )
                )
            records.append(
                dict(
                    tensors=tensors, scalars=[int(args.scalar(i)) & ((1 << 64) - 1) for i in range(args.scalar_count())]
                )
            )
        self.records[name] = records
        return self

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
        result = []
        for child, windows in enumerate(self.windows):
            args = TaskArgs()
            for window in windows:
                args.add_tensor(self._window_tensor(window), TensorArgType.INOUT)
            for value, transfer in self.external[child]:
                args.add_tensor(value, TensorArgType.INOUT, transfer=transfer)
            for _ in range(max(map(len, self.external), default=0) - len(self.external[child])):
                args.add_tensor(self._window_tensor(windows[0]), TensorArgType.INOUT)
            result.append(args)
        return result

    def signature(self):
        count = len(self.windows[0]) + max(map(len, self.external), default=0)
        if count > 256:
            raise ValueError("native root-window and retained metadata ABI exceeds 256 tensors")
        return [D.INOUT] * count

    def generate(self, build_dir, namespace="native_bindings"):
        if not re.fullmatch(r"[a-zA-Z_]\w*(?:::[a-zA-Z_]\w*)*", namespace):
            raise ValueError("invalid native binding namespace")
        manifest = dict(devices=self.devices, records=self.records, namespace=namespace)
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
        output = Path(build_dir) / ("bindings-" + hashlib.sha256(canonical.encode()).hexdigest())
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
