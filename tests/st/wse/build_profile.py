# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build an isolated WSE test model and run a script against its libraries."""

import argparse
import hashlib
import json
import runpy
import shutil
import sys
from pathlib import Path

from simpler_setup.environment import PROJECT_ROOT
from simpler_setup.platform_info import load_build_config
from simpler_setup.runtime_builder import RuntimeBuilder

L0_L39_CONFIG = Path(__file__).parent / "configs/dsv41_l0_l39.json"
DEFAULT_CONFIG = PROJECT_ROOT / "src/wse/platform/config/default_simulation.json"


def load_profile(config):
    base = json.loads(DEFAULT_CONFIG.read_text())
    overrides = json.loads(Path(config).read_text())
    return {section: {**base.get(section, {}), **overrides.get(section, {})} for section in (*base, *overrides)}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def profile_digest(config):
    spec = load_profile(config)
    return hashlib.sha256(json.dumps(spec, indent=2).encode()).hexdigest()


def build_profile(config, build_root, *, cache_dir=None):
    config, build_root = Path(config).resolve(strict=True), Path(build_root).resolve()
    # The canonical build supplies the same PE ABI and process-global context.
    builder = RuntimeBuilder("wsesim")
    base = builder.get_binaries("host_build_graph")
    canonical_hashes = {str(p): digest(p) for p in (base.host_path, base.aicore_path, base.sim_context_path)}
    output = build_root / "lib/wse/sim/host_build_graph"
    context = build_root / "lib" / base.sim_context_path.name
    if output == base.host_path.resolve().parent or context == base.sim_context_path.resolve():
        raise ValueError("A test model requires an independent build directory")
    output.mkdir(parents=True, exist_ok=True)
    spec = load_profile(config)
    resolved_config = build_root / "resolved_config.json"
    resolved_config.write_text(json.dumps(spec, indent=2) + "\n")
    shutil.copy2(base.sim_context_path, context)
    shutil.copy2(base.aicore_path, output / base.aicore_path.name)
    runtime_dir = PROJECT_ROOT / "src/wse/runtime/host_build_graph"
    build_config = load_build_config(runtime_dir / "build_config.py")
    includes, sources = builder._resolve_target_dirs(runtime_dir, build_config, "host")
    host = builder._runtime_compiler.compile(
        "host",
        includes,
        sources,
        build_dir=str(cache_dir if cache_dir is not None else build_root / "cache"),
        output_dir=output,
        cmake_defines={
            "SIMPLER_WSE_CONFIG_FILE": str(resolved_config),
            "SIMPLER_RUNTIME_NAME": "host_build_graph",
            "SIMPLER_PTO_ISA_BUILD_COMMIT": (PROJECT_ROOT / "pto_isa.pin").read_text().strip(),
            "SIMPLER_DFX": "1",
            "SIMPLER_ORCH_PROFILING": "0",
            "SIMPLER_SCHED_PROFILING": "0",
            "SIMPLER_TENSORMAP_PROFILING": "0",
        },
    )
    assert all(digest(Path(p)) == h for p, h in canonical_hashes.items())
    manifest = {
        "config": str(config),
        "config_sha256": profile_digest(config),
        "hardware": spec["hardware"],
        "lib_dir": str(build_root / "lib"),
        "binaries": {str(p): digest(p) for p in (host, output / base.aicore_path.name, context)},
        "canonical_binaries_unchanged": canonical_hashes,
    }
    (build_root / "profile.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def probe(config, lib_dir=None, device_id=0):
    import torch  # noqa: PLC0415
    from simpler import Worker, WorkerSpec  # noqa: PLC0415

    spec = load_profile(config)
    count = spec["hardware"]["core_count"]
    previous = RuntimeBuilder._LIB_DIR
    if lib_dir is not None:
        RuntimeBuilder._LIB_DIR = Path(lib_dir)
    worker = Worker(WorkerSpec(2, device_id=device_id), platform="wsesim", runtime="host_build_graph")
    try:
        worker.init()
        memory = worker.device_memory()
        for core in range(count):
            assert memory.get_base_addr(coreid=core).nbytes > 0
        try:
            memory.get_base_addr(coreid=count)
        except (ValueError, RuntimeError):
            pass
        else:
            raise AssertionError("Runtime exposes a Core outside the selected model")
        address = memory.get_base_addr(coreid=count - 1)
        value = torch.tensor([count], dtype=torch.int32)
        worker.copy_to(address, value)
        actual = torch.zeros_like(value)
        worker.copy_from(actual, address)
        assert actual.tolist() == [count]
        return {
            "status": "PASS",
            "core_count": count,
            "last_Core_roundtrip": count - 1,
            "first_invalid_Core_rejected": count,
            "last_Core_bytes": memory.get_base_addr(coreid=count - 1).nbytes,
        }
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--build-root", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    manifest = build_profile(args.config, args.build_root)
    if args.run is None:
        result = probe(args.config, manifest["lib_dir"])
        (args.build_root / "probe.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
        return
    RuntimeBuilder._LIB_DIR = Path(manifest["lib_dir"])
    script = args.run.resolve(strict=True)
    remainder = args.script_args[1:] if args.script_args[:1] == ["--"] else args.script_args
    sys.argv = [str(script), *remainder]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
