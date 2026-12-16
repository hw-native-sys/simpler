# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Generate direct native Args constructors from original Host argument builders."""

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from simpler.task_interface import DataType, TaskArgs, TensorArgType, get_element_size


@dataclass
class NativeBindings:
    memories: list
    core_ids: tuple
    device_ids: tuple
    records: list = field(init=False)
    name: str = ""
    declarations: set = field(default_factory=set)

    def __post_init__(self):
        if len(self.memories) != len(self.device_ids) or len(set(self.device_ids)) != len(self.device_ids):
            raise ValueError("native bindings require distinct physical Device windows")
        self.records = [[] for _ in self.memories]

    def submit_next_level_group(self, _handle, arguments, _config, *, workers):
        for child, args in zip(workers, arguments, strict=True):
            self.records[child].append((self.name, args))

    def declare(self, *names):
        self.declarations.update(names)

    def capture(self, name, function, *args, **kwargs):
        self.declare(name)
        self.name = name
        function(self, *args, **kwargs)

    def manifest(self):
        result = []
        for child, calls in enumerate(self.records):
            memory = self.memories[child]
            windows = [memory.get_base_addr(coreid=core) for core in self.core_ids]
            windows.append(memory.get_base_addr(memory="global"))
            descriptors = [window.tensor(shapes=(1,), dtype=DataType.UINT8).buffer for window in windows]
            records = []
            for name, args in calls:
                tensors = []
                for slot in range(args.tensor_count()):
                    tensor = args.tensor(slot)
                    window = next((i for i, descriptor in enumerate(descriptors) if tensor.buffer == descriptor), None)
                    if window is None:
                        raise ValueError("native argument is outside its actual Device windows")
                    extent = 1 + sum((s - 1) * t for s, t in zip(tensor.shapes, tensor.strides, strict=True))
                    extent *= int(get_element_size(tensor.dtype))
                    if tensor.byte_offset < 0 or extent + tensor.byte_offset > windows[window].nbytes:
                        raise ValueError("native argument exceeds its actual window")
                    tensors.append(
                        dict(
                            window=window,
                            offset=tensor.byte_offset,
                            dtype=int(tensor.dtype),
                            tag=args.tag(slot).value,
                            shapes=list(tensor.shapes),
                            strides=list(tensor.strides),
                        )
                    )
                records.append(
                    dict(
                        name=name,
                        tensors=tensors,
                        scalars=[int(args.scalar(i)) & ((1 << 64) - 1) for i in range(args.scalar_count())],
                    )
                )
            result.append(dict(device_id=self.device_ids[child], calls=records))
        return result

    def generate(self, build_dir, *, families, namespace, header):
        if not re.fullmatch(r"[a-zA-Z_]\w*(?:::[a-zA-Z_]\w*)*", namespace):
            raise ValueError("invalid native binding namespace")
        if not re.fullmatch(r"[a-zA-Z_]\w*\.h", header):
            raise ValueError("invalid native binding header")
        manifest = self.manifest()
        canonical = json.dumps(
            dict(
                devices=manifest,
                declarations=sorted(self.declarations),
                families=families,
                namespace=namespace,
                header=header,
            ),
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode()).hexdigest()
        output = Path(build_dir) / ("bindings-" + digest)
        output.mkdir(parents=True, exist_ok=True)
        names = sorted(self.declarations | {name for members in families.values() for name in members})
        identifiers = {name: re.sub(r"[^a-zA-Z0-9_]", "_", name) for name in names}
        if len(set(identifiers.values())) != len(names):
            raise ValueError("binding names have colliding C++ identifiers")
        lines = ["#pragma once", f"namespace {namespace} {{", "using namespace dsv41::orchestration;"]
        for name in names:
            lines += [
                f"inline NativeArgs {identifiers[name]}(const ChipTaskArgs &root) {{",
                "(void)root;",
                "NativeArgs result;",
                "switch (rt_wse_device_id()) {",
            ]
            for device in manifest:
                lines.append(f"case {device['device_id']}: {{")
                for call in device["calls"]:
                    if call["name"] != name:
                        continue
                    lines += ["{", f"auto args = std::make_unique<NativeArguments>({len(call['tensors'])});"]
                    for index, tensor in enumerate(call["tensors"]):
                        shape = ",".join(str(value) + "u" for value in tensor["shapes"])
                        stride = ",".join(str(value) + "u" for value in tensor["strides"])
                        lines.append(
                            f"args->tensor({index}, root, {tensor['window']}, {tensor['offset']}ull, "
                            f"static_cast<DataType>({tensor['dtype']}), {{{shape}}}, {{{stride}}}, "
                            f"static_cast<TensorArgType>({tensor['tag']}));"
                        )
                    for scalar in call["scalars"]:
                        lines.append(f"args->value.add_scalar(0x{scalar:016x}ull);")
                    words = [len(call["tensors"]), len(call["scalars"])]
                    for tensor in call["tensors"]:
                        words += [
                            tensor["window"],
                            tensor["offset"],
                            tensor["dtype"],
                            tensor["tag"],
                            len(tensor["shapes"]),
                        ]
                        words += tensor["shapes"] + tensor["strides"]
                    words += call["scalars"]
                    signature = 0xCBF29CE484222325
                    for word in words:
                        signature = ((signature ^ word) * 0x100000001B3) & ((1 << 64) - 1)
                    lines += [f"args->verify(root, 0x{signature:016x}ull);", "result.push_back(std::move(args));", "}"]
                lines += ["break;", "}"]
            lines += ['default: throw std::invalid_argument("unbound physical Device");', "}", "return result;", "}"]
        for family, members in families.items():
            lines += [f"inline NativeArgs {family}(const ChipTaskArgs &root, unsigned slot) {{", "switch (slot) {"]
            for slot, name in enumerate(members):
                lines.append(f"case {slot}: return {identifiers[name]}(root);")
            lines += ['default: throw std::invalid_argument("unbound source slot");', "}", "}"]
        lines.append(f"}}  // namespace {namespace}")
        text = "\n".join(lines) + "\n"
        path = output / header
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
        (output / "bindings.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return output, digest

    def root_arguments(self, *, gm_extent, scalar):
        arguments = []
        for memory in self.memories:
            args = TaskArgs()
            for core in self.core_ids:
                window = memory.get_base_addr(coreid=core)
                args.add_tensor(window.tensor(shapes=(window.nbytes,), dtype=DataType.UINT8), TensorArgType.INOUT)
            gm = memory.get_base_addr(memory="global")
            if not 0 < gm_extent <= min(gm.nbytes, 2**32 - 1):
                raise ValueError("native root GM window exceeds its bounded extent")
            args.add_tensor(gm.tensor(shapes=(gm_extent,), dtype=DataType.UINT8), TensorArgType.INOUT)
            args.add_scalar(scalar)
            arguments.append(args)
        return tuple(arguments)
