# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Share stage code across layers. Store only the verified native argument records per invocation."""

from pathlib import Path

from simpler_setup.kernel_compiler import KernelCompiler

from ...layers.l0_swa import program as swa
from ...operators.dspark_target_hidden import program as hidden

# Child IDs are shared by the entire submission. Give distinct binaries their own ID.
_FLASH_GATE = {14: 246, 238: 252}
_C1 = {**_FLASH_GATE, 244: 245}
_C2 = {14: 246, 101: 247, 244: 248}
KERNEL_VARIANTS = {
    "swa": {**_FLASH_GATE, 244: 248},
    "c1_full": {**_C1, 101: 247},
    "c1_reindex": _C1,
    "c1_reuse": _C1,
    "c2_full": {**_C2, 130: 249, 132: 250},
    "c2_reuse": {**_C2, 134: 251},
}


def _values(items):
    return "{" + ",".join(map(str, items)) + "}"


class Table:
    def __init__(self, sram_windows, root_args, *peer_args):
        self.sram_windows = sram_windows
        self.roots = (root_args, *peer_args)
        self.layouts = {}
        self.fields = []
        self.scalars = []

    def record(self, args, home, root):
        tensors, scalars = args["tensors"], args["scalars"]
        first, scalar = len(self.fields), len(self.scalars)
        words = [len(tensors), len(scalars)]
        for t in tensors:
            offset, dtype, tag = t["offset"], t["dtype"], t["tag"]
            shape, stride = t["shapes"], t["strides"]
            passthrough = t.get("passthrough", False)
            window = home if passthrough else t["window"]
            if passthrough and (window is None or t["window"] != self.sram_windows):
                raise ValueError("unexpected external backbone tensor")
            if not passthrough and not 0 <= window < self.sram_windows:
                raise ValueError("invalid backbone SRAM window")
            # Sign carriers against this rank's actual application window,
            # excluding any graph-managed receiver storage.
            if t.get("carrier"):
                shape = root.tensor(window).shapes
            layout = (dtype, tag, tuple(shape), tuple(stride), passthrough)
            slot = self.layouts.setdefault(layout, len(self.layouts))
            self.fields.append(f"{{{window},{slot},{offset}}}")
            words.extend((window, offset, dtype, tag, len(shape), *shape, *stride))
        self.scalars.extend(scalars)
        signature = 0xCBF29CE484222325
        for word in words + scalars:
            signature = ((signature ^ word) * 0x100000001B3) & ((1 << 64) - 1)
        return _values((first, len(tensors), scalar, len(scalars), f"0x{signature:x}ull"))

    @staticmethod
    def _ranks(devices, layers, peer_layers):
        # A group has one ChipCallable. Each device needs its own verified records
        # (including peer IDs, native addresses and offsets), but shares stage IDs.
        ranks = (layers,) if peer_layers is None else (layers, peer_layers)
        if len(devices) != len(ranks):
            raise ValueError("expected one backbone table per device")
        if peer_layers is not None:
            if len(layers) != len(peer_layers):
                raise ValueError("EP2 ranks must have the same number of layers")
            for left, right in zip(layers, peer_layers, strict=True):
                if any(set(a or ()) != set(b or ()) for a, b in zip(left, right, strict=True)):
                    raise ValueError("EP2 ranks must use the same layer stages")
        return ranks

    def _stage_rows(self, ranks, steps, homes, group, name):
        for rank, root in zip(ranks, self.roots, strict=True):
            for step, data in zip(steps, rank, strict=True):
                records = (data[group] or {}).get(name)
                yield "{}" if records is None else self.record(records, homes.get(step.cache), root)

    def write(self, path, steps, devices, layers, *, features=None, peer_layers=None):
        sram_windows = self.sram_windows
        ranks = self._ranks(devices, layers, peer_layers)
        if len(steps) != len(layers):
            raise ValueError("expected one layer per backbone step")
        path.mkdir(parents=True, exist_ok=True)
        families = {step.family for step in steps}
        features = features or {}
        taps = [1 + hidden.FEATURE_LAYERS.index(step.layer) if step.layer in features else 0 for step in steps]
        headers = ["#pragma once", f"#define DSV41_TARGET_HIDDEN {int(any(taps))}"]
        headers.extend(f"#define DSV41_HAS_{name.upper()} {int(name in families)}" for name in KERNEL_VARIANTS)
        rows = []
        homes = {s.layer: sram_windows + i for i, s in enumerate(s for s in steps if s.family.endswith("_full"))}
        if len(self.roots) != len(ranks) or any(
            root.tensor_count() != sram_windows + len(homes) or root.scalar_count() for root in self.roots
        ):
            raise ValueError("expected one SRAM and cache root per backbone rank")
        for group, namespace in enumerate(
            ("backbone_bindings", "dsv41::mla_prolog::bindings", "dsv41::sparse_attn::bindings")
        ):
            headers.append(f"namespace {namespace} {{")
            names = sorted({key for data in layers for key in data[group] or {}})
            for name in names:
                index = len(rows) // (len(steps) * len(ranks))
                headers.append(
                    f"inline auto {name}(const ChipTaskArgs &root) {{ return dsv41::backbone::bind(root,{index}); }}"
                )
                rows.extend(self._stage_rows(ranks, steps, homes, group, name))
            if group == 1:
                headers.append(f"inline constexpr unsigned SignatureSize = {sram_windows};")
            headers.append("}")
        for alias in ("l0_bindings", "l2_bindings", "paged_bindings"):
            headers.append(f"namespace {alias} = backbone_bindings;")
        (path / "bindings.h").write_text("\n".join(headers) + "\n")
        (path / "layer_features.h").write_text(
            "#pragma once\n"
            f"#define DSV41_ENGRAM {int(any('engram' in data[0] for data in layers))}\n"
            f"#define DSV41_COMBINE {int(any('combine' in data[0] for data in layers))}\n"
        )
        for name in ("mla_bindings.h", "sparse_bindings.h"):
            (path / name).write_text('#pragma once\n#include "bindings.h"\n')
        with (path / "table.h").open("w") as out:
            print("#pragma once\nnamespace dsv41::backbone {", file=out)
            print(
                f"constexpr unsigned Layers = {len(steps)}, Ranks = {len(ranks)}, "
                f"Stages = {len(rows) // (len(steps) * len(ranks))}, "
                f"RootTensors = {sram_windows + len(homes)};",
                file=out,
            )
            print("constexpr unsigned Devices[] =", _values(devices), ";", file=out)
            print("enum class Family {swa,c2_full,c2_reuse,c1_full,c1_reindex,c1_reuse};", file=out)
            print("constexpr Family Families[] =", _values("Family::" + step.family for step in steps), ";", file=out)
            print("constexpr KernelVariant Variants[] = {", file=out)
            for family, variants in KERNEL_VARIANTS.items():
                for kernel, child in variants.items():
                    print(f"{{Family::{family}, {kernel}, {child}}},", file=out)
            print("};", file=out)
            if features:
                print("constexpr unsigned FeatureOffsets[][80][4] = {", file=out)
                for index in hidden.FEATURE_LAYERS:
                    print(_values(_values(row) for row in features[index]), ",", file=out)
                print("};", file=out)
                print("constexpr unsigned Capture[] =", _values(taps), ";", file=out)
            print("constexpr bool Engram[] =", _values(int("engram" in data[0]) for data in layers), ";", file=out)
            print("inline const Layout Layouts[] = {", file=out)
            for dtype, tag, shape, stride, ref in self.layouts:
                print(
                    f"{{DataType({dtype}), TensorArgType({tag}), {_values(shape)}, {_values(stride)}, {int(ref)}}},",
                    file=out,
                )
            print("};", file=out)
            for typ, name, values in (
                ("Field", "Fields", self.fields),
                ("Record", "Records", rows),
                ("uint64_t", "Scalars", [f"{i}ull" for i in self.scalars]),
            ):
                print(f"constexpr {typ} {name}[] = {{", file=out)
                for i in range(0, len(values), 32):
                    print(",".join(values[i : i + 32]) + ",", file=out)
                print("};", file=out)
            print("}", file=out)


def compile_root(path, *, platform):
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    return KernelCompiler(platform).compile_orchestration(
        "host_build_graph", str(source), build_dir=str(path), extra_include_dirs=[str(path)]
    )


def children(model):
    result = []
    for family, built in model.built.items():
        if isinstance(built, dict) and "children" in built:
            kernels = built["children"]
        else:
            kernels = swa.compile_children(swa._descriptor(built), include_front=True)
        variants = KERNEL_VARIANTS.get(family, {})
        result.extend((variants.get(kid, kid), child) for kid, child in kernels)
    if model.features:
        result.append(hidden.child(model.root / "target_hidden"))
    feature_layer = next((x for x in model.layers if "engram" in x.bindings.records), model.layers[0])
    return swa.layer_children(
        swa._descriptor(feature_layer.built), feature_layer.bindings, model.root / "bindings.h", result
    )
