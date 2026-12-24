# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile the checked-in A5 HBG sources into Simpler callables."""

import hashlib
import json
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from simpler.task_interface import ArgDirection, ChipCallable, CoreCallable

from simpler_setup.compile_paths import compiler_visible_path
from simpler_setup.compile_pool import compile_slot, current_compile_workers
from simpler_setup.elf_parser import extract_text_section
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.platform_info import load_build_config
from simpler_setup.pto_isa import ensure_pto_isa_root
from simpler_setup.scene_test_cache import (
    compile_artifact_key,
    compile_incore_artifact_key,
    get_or_compile,
    get_or_compile_incore,
)

CASE_DIR = Path(__file__).resolve().parent
KERNEL_CONFIG = CASE_DIR / "kernel_config.json"
PROGRAM = "k5"
RUNTIME = "host_build_graph"


def _exports(path):
    output = subprocess.check_output(["readelf", "-Ws", path], text=True, timeout=30)
    exports = set()
    for line in output.splitlines():
        columns = line.split()
        if len(columns) != 8:
            continue
        _, _, _, symbol_type, binding, visibility, section, name = columns
        if symbol_type == "FUNC" and binding in ("GLOBAL", "WEAK") and visibility in ("DEFAULT", "PROTECTED"):
            if section.isdecimal():
                exports.add(name)
    return exports


def _aliases(exports):
    variants = {}
    for symbol in sorted(exports):
        for suffix in (".vector", "_mix_aiv"):
            if symbol.endswith(suffix):
                variants.setdefault(symbol.removesuffix(suffix), []).append(symbol)
                break
    return [
        f"--defsym={logical}={names[0]}"
        for logical, names in variants.items()
        if logical and logical not in exports and len(names) == 1
    ]


def _run(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=900, check=False)
    if result.returncode:
        raise RuntimeError(f"{command[0]} returned {result.returncode}: {result.stderr}")


def _vpto_object(toolchain, source, directory, index):
    native = directory / f"vf_{index}.native.o"
    output = directory / f"vf_{index}.o"
    # Match the device codegen flags used by the original VPTO helper build.
    _run(
        [
            toolchain.cxx_path,
            "--cce-aicore-arch=dav-c310-vec",
            "--cce-aicore-only",
            "-O2",
            "--cce-generic-addrspace=off",
            "-cce-bitcode-is-aicore",
            "-Wno-override-module",
            "-dc",
            "--cce-long-scbz=true",
            "-mllvm",
            "-cce-dyn-kernel-stack-size=true",
            "-mllvm",
            "-cce-vf-enable-ub-dead-st-elimination=false",
            "-mllvm",
            "-cce-vf-auto-sync=off",
            "-mllvm",
            "-cce-simt-fpmath-combine=false",
            "-mllvm",
            "--cce-res-usage",
            "-c",
            "-x",
            "ir",
            str(source),
            "-o",
            str(native),
        ]
    )
    _run([toolchain.linker_path, "-r", *_aliases(_exports(native)), str(native), "-o", str(output)])
    return str(output)


def _compile_incore(compiler, kernel, includes):
    toolchain = compiler.ccec
    assert toolchain is not None
    helpers = kernel.get("vpto_sources", ())
    flags = toolchain.get_compile_flags(core_type=kernel["core_type"])
    # Full debug information can crash BiSheng with optimized A5 kernels.
    flags = ["-gline-tables-only" if flag == "-g" else flag for flag in flags]
    if kernel.get("external"):
        flags = [*flags, "-DASCENDC_DUMP=0", "-fdata-sections", "-ffunction-sections"]
    with TemporaryDirectory(prefix="dsv41-incore-") as path:
        directory = Path(path)
        compiled = directory / "incore.o"
        image = directory / "incore.elf"
        _run(
            [
                toolchain.cxx_path,
                *flags,
                *(["-ffunction-sections"] if helpers else []),
                *(f"-I{compiler_visible_path(include)}" for include in includes),
                "-o",
                str(compiled),
                str(compiler_visible_path(kernel["source"])),
            ],
        )
        objects = [_vpto_object(toolchain, source, directory, index) for index, source in enumerate(helpers)]
        link_flags = ["--gc-sections"] if kernel.get("external") else []
        if helpers:
            order = directory / "entry.order"
            order.write_text("kernel_entry\n")
            link_flags.append(f"--symbol-ordering-file={order}")
        _run([toolchain.linker_path, "-e", "kernel_entry", *link_flags, "-o", str(image), str(compiled), *objects])
        try:
            return extract_text_section(image)
        except ValueError as error:
            raise ValueError(f"{kernel['source']}: {error}") from error


def program_inputs(compiler, isa, config):
    """Resolve kernel sources and search paths for compilation and read-only cache lookup."""
    cann = Path(compiler.ccec.ascend_home_path)
    spec = json.loads(config.read_text())
    cann_arch = cann / f"{platform.machine()}-linux"
    for unit in (spec["orchestration"], *spec["incores"]):
        unit["source"] = config.parent / unit["source"]
        unit["signature"] = [ArgDirection[name] for name in unit["signature"]]
        if "vpto_sources" in unit:
            unit["vpto_sources"] = [config.parent / path for path in unit["vpto_sources"]]
        if "extra_include_dirs" in unit:
            unit["extra_include_dirs"] = [
                str(Path(path.replace("$CANN_ARCH", str(cann_arch), 1).replace("$PTO_ISA", str(isa / "include"), 1)))
                if path.startswith("$")
                else str(config.parent / path)
                for path in unit["extra_include_dirs"]
            ]
    defaults = _defaults(compiler, isa)
    for kernel in spec["incores"]:
        kernel["include_dirs"] = (*defaults, *kernel.get("extra_include_dirs", ()))
    dirs, units = compiler.get_orchestration_cache_inputs(RUNTIME)
    inputs = [(path, dirs) for path in [spec["orchestration"]["source"], *units]]
    return spec, inputs


def _defaults(compiler, isa):
    base = compiler.project_root / "src/a5/runtime" / RUNTIME
    build = load_build_config(base / "build_config.py")
    return [
        str(isa / "include"),
        str(isa / "include/pto"),
        *compiler.get_incore_include_dirs(),
        *(str(base / path) for path in build["aicore"]["include_dirs"]),
        str(compiler.project_root / "src/common"),
        str(compiler.project_root / "src/common/task_interface"),
    ]


def compile_program(*, cache_only=False, config=KERNEL_CONFIG, program=PROGRAM):
    compiler = KernelCompiler(platform="a5")
    isa = Path(ensure_pto_isa_root())
    spec, inputs = program_inputs(compiler, isa, config)
    orchestration = spec["orchestration"]
    kernels = spec["incores"]
    native_key = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    jobs = []
    for kernel in kernels:
        metadata = {
            "platform": "a5",
            "compiler": compiler.incore_compile_cache_token(kernel["core_type"]),
            "source_version": native_key,
            "external": bool(kernel.get("external")),
            "helpers": [hashlib.sha256(source.read_bytes()).hexdigest() for source in kernel.get("vpto_sources", ())],
        }
        key = compile_incore_artifact_key(metadata, kernel["source"], kernel["include_dirs"])
        jobs.append((kernel, key))
    key = compile_artifact_key(
        {
            "program": program,
            "orchestration_entry": orchestration["function_name"],
            "orchestration_signature": orchestration["signature"],
            "compiler": compiler.compile_cache_token(RUNTIME, ["aic", "aiv"]),
            "kernels": [(kernel["func_id"], kernel["signature"], key) for kernel, key in jobs],
        },
        inputs,
    )

    def compile_kernel(job):
        kernel, key = job

        def build():
            with compile_slot():
                return _compile_incore(compiler, kernel, kernel["include_dirs"])

        binary = get_or_compile_incore(key, build, require_text_alignment=True)
        return kernel["func_id"], CoreCallable.build(signature=kernel["signature"], binary=binary)

    def build():
        if cache_only:
            raise RuntimeError(f"Missing prepared A5 HBG callable for {program}")
        with ThreadPoolExecutor(max_workers=current_compile_workers()) as executor:
            children = executor.map(compile_kernel, jobs)
            binary = compiler.compile_orchestration(RUNTIME, orchestration["source"])
            return ChipCallable.build(
                signature=orchestration["signature"],
                func_name=orchestration["function_name"],
                binary=binary,
                children=list(children),
                config_name=orchestration.get("config_name", ""),
            )

    return get_or_compile(key, build), tuple(spec["host_tensor_indices"])
