#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Pre-build all runtime variants for available platforms.

Detects available toolchains and builds all runtime binaries using
persistent build directories (build/cache/) for incremental compilation.
Final binaries are placed in build/lib/{arch}/{variant}/{runtime}/.

Usage:
    python simpler_setup/build_runtimes.py                     # auto-detect platforms
    python simpler_setup/build_runtimes.py --platforms a2a3sim  # build specific platform
    python simpler_setup/build_runtimes.py --list               # list buildable platforms
"""

import argparse
import logging
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import cache
from pathlib import Path
from typing import Optional

# Pre-install bootstrap: this script is invoked by CMake during `pip install .`
# before simpler_setup/simpler are on sys.path. Point at the source tree so
# `from simpler_setup...` (which eagerly imports `simpler` via its __init__.py)
# resolves.
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "python"))

from simpler_setup.platform_info import (  # noqa: E402
    PROJECT_ROOT,
    discover_runtimes,
    parse_platform,
    runtime_builds_by_default,
)
from simpler_setup.runtime_builder import RuntimeBuilder, platform_embeds_pto_isa  # noqa: E402
from simpler_setup.sanitizers import SANITIZER_PRESETS, resolve, validate  # noqa: E402

logger = logging.getLogger(__name__)

_PROFILING_DEFAULTS = {
    "SIMPLER_DFX": 1,
    "SIMPLER_ORCH_PROFILING": 0,
    "SIMPLER_SCHED_PROFILING": 0,
    "SIMPLER_TENSORMAP_PROFILING": 0,
}


def _profiling_config(values: dict[str, Optional[int]]) -> Optional[dict[str, str]]:
    """Return a complete, validated profiling configuration when requested."""
    if all(value is None for value in values.values()):
        return None

    config = {name: _PROFILING_DEFAULTS[name] if value is None else value for name, value in values.items()}
    if config["SIMPLER_ORCH_PROFILING"] and not config["SIMPLER_DFX"]:
        raise ValueError("SIMPLER_ORCH_PROFILING requires SIMPLER_DFX=1")
    if config["SIMPLER_SCHED_PROFILING"] and not config["SIMPLER_DFX"]:
        raise ValueError("SIMPLER_SCHED_PROFILING requires SIMPLER_DFX=1")
    if config["SIMPLER_TENSORMAP_PROFILING"] and not config["SIMPLER_ORCH_PROFILING"]:
        raise ValueError("SIMPLER_TENSORMAP_PROFILING requires SIMPLER_ORCH_PROFILING=1")
    return {name: str(value) for name, value in config.items()}


@cache
def a5_urma_toolchain_available(ascend_home: str) -> bool:
    """Check SDK declarations required by the pinned, unconditional A5 URMA provider."""
    compiler = shutil.which("g++")
    if not compiler or not ascend_home:
        return False
    source = """
#include <hccl/hccl_res.h>
void probe() {
    HcclChannelConfig config{};
    (void)config;
    (void)HCCL_CHANNEL_CONFIG_SHARED_QUEUE_TAG_MAX_LEN;
    (void)HCCL_CHANNEL_CONFIG_TYPE_IS_SHARED_QUEUE;
    (void)HCCL_CHANNEL_CONFIG_TYPE_SHARED_QUEUE_TAG;
    (void)&HcclChannelConfigCreate;
    (void)&HcclChannelConfigSetInt;
    (void)&HcclChannelConfigSetStr;
    (void)&HcclChannelAcquireWithConfig;
    (void)&HcclChannelConfigDestroy;
}
"""
    try:
        result = subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-fsyntax-only",
                "-x",
                "c++",
                "-",
                f"-I{ascend_home}/include",
                f"-I{ascend_home}/pkg_inc/base",
            ],
            input=source,
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def detect_buildable_platforms() -> list:
    """Detect which platforms can be built with available toolchains.

    Returns:
        List of platform strings, e.g. ["a2a3sim", "a5sim"] when only gcc is available,
        or onboard variants whose compiler and SDK prerequisites are available.
    """
    platforms = []

    # Sim platforms: only need gcc/g++
    if shutil.which("gcc") and shutil.which("g++"):
        platforms.extend(["a2a3sim", "a5sim", "wsesim"])

    # Onboard platforms: need ccec + cross-compiler from ASCEND_HOME_PATH.
    has_ccec = shutil.which("ccec") is not None

    ascend_home = os.environ.get("ASCEND_HOME_PATH", "")
    cross_gxx = os.path.join(ascend_home, "tools", "hcc", "bin", "aarch64-target-linux-gnu-g++")
    has_cross = os.path.isfile(cross_gxx)

    if has_cross and has_ccec:
        platforms.extend(["a2a3", "a5"])

    return platforms


class _MissingRuntimeConfig(ValueError):
    """An explicitly requested platform has no runtime build configuration."""


def _resolve_build_platforms(platforms: Optional[list[str]]) -> list[str]:
    """Check platform support before filtering by runtime name."""
    if platforms is None:
        return detect_buildable_platforms()

    for platform in platforms:
        arch, _ = parse_platform(platform)
        if not discover_runtimes(arch):
            raise _MissingRuntimeConfig(
                f"No runtime configurations found for {platform!r}. "
                f'Use KernelCompiler("{platform}") to compile standalone kernels.'
            )
    return platforms


def requested_runtimes(explicit: Optional[list] = None) -> list[str]:
    """The runtimes a caller named, from the argument or SIMPLER_BUILD_RUNTIMES.

    Empty means "whatever builds by default". Naming a runtime builds it even
    when its build_config.py opts out of the default set.
    """
    if explicit:
        return [name for name in explicit if name]
    return [name for name in os.environ.get("SIMPLER_BUILD_RUNTIMES", "").replace(",", " ").split() if name]


def select_runtimes(arch: str, discovered: list[str], only: Optional[list] = None) -> tuple[list[str], list[str]]:
    """Split this arch's discovered runtimes into the ones to build and the rest.

    A name the caller asked for is built whatever its build_config says. A name
    this arch does not carry is simply not among its runtimes: an arch-exclusive
    runtime is a legal thing to ask for while building several platforms, and
    rejecting it here would end the build at whichever arch came first. Whether
    the name exists anywhere is `reject_unknown_runtimes`, once, over the set of
    platforms actually requested.
    """
    named = requested_runtimes(only)
    if named:
        return [name for name in discovered if name in named], []
    keep = [name for name in discovered if runtime_builds_by_default(arch, name)]
    return keep, [name for name in discovered if name not in keep]


def reject_unknown_runtimes(platforms: list, only: Optional[list] = None) -> None:
    """Fail on a requested runtime no requested platform's arch carries.

    A typo would otherwise read as a runtime that needs no work, and the build
    would succeed having produced nothing the caller asked for.
    """
    named = requested_runtimes(only)
    if not named:
        return
    arches = sorted({parse_platform(p)[0] for p in platforms})
    carried = {name for arch in arches for name in discover_runtimes(arch)}
    unknown = sorted(name for name in named if name not in carried)
    if unknown:
        raise ValueError(
            f"No runtime goes by: {', '.join(unknown)} under any of the requested arches [{', '.join(arches)}]"
        )


def _platform_runtimes(platform: str, arch: str, only: Optional[list]) -> list[str]:
    """The runtimes to build for one platform, naming the ones left out."""
    discovered = discover_runtimes(arch)
    if not discovered:
        logger.warning(f"  {platform}: no runtimes found, skipping")
        return []
    selected, skipped = select_runtimes(arch, discovered, only)
    if skipped:
        logger.info(f"  {platform}: not built by default, name it to build it: {', '.join(skipped)}")
    if not selected:
        logger.warning(f"  {platform}: no runtime left to build, skipping")
    return selected


def build_all(
    lib_dir: Path,
    cache_dir: Path,
    platforms: Optional[list] = None,
    sanitizer: str = "none",
    profiling_config: Optional[dict[str, str]] = None,
    only: Optional[list] = None,
) -> None:
    """Build all runtime variants for the given platforms.

    Args:
        lib_dir: Final binary output directory (lib/).
        cache_dir: Persistent cmake build directory (build/cache/).
        platforms: List of platform strings. None = auto-detect.
        sanitizer: Sanitizer preset (asan/ubsan/tsan/none) or raw `-fsanitize`
            token list. Only host-compiled targets honor it; see
            BuildTarget.gen_cmake_args.
        profiling_config: Complete profiling macro configuration for sim
            runtime targets. None keeps the source defaults.
        only: Runtime names to build, overriding each one's BUILD_BY_DEFAULT.
            None or empty falls back to SIMPLER_BUILD_RUNTIMES, then to the
            default set.
    """
    # Override default paths to respect CLI args
    RuntimeBuilder._LIB_DIR = lib_dir
    RuntimeBuilder._CACHE_DIR = cache_dir

    # Resolve the preset to `-fsanitize` tokens and stash on RuntimeCompiler so
    # every host cmake configure below picks it up (default "" = no sanitizer).
    from simpler_setup.runtime_compiler import RuntimeCompiler  # noqa: PLC0415

    tokens = resolve(sanitizer)
    validate(tokens)
    RuntimeCompiler._sanitizers = tokens
    if tokens:
        logger.info(f"Building with sanitizers: {tokens} (host targets only)")

    platforms = _resolve_build_platforms(platforms)

    if "a5" in platforms and not a5_urma_toolchain_available(os.environ.get("ASCEND_HOME_PATH", "")):
        raise RuntimeError(
            "A5 onboard build requires CANN HCCL channel-config APIs "
            "(including HcclChannelAcquireWithConfig) for the URMA provider. "
            "Set ASCEND_HOME_PATH to a compatible SDK and rebuild. "
            "To build only A2/A3 or simulation, explicitly select those build targets."
        )

    if not platforms:
        logger.warning("No buildable platforms detected (missing gcc/g++?)")
        return

    logger.info(f"Building for platforms: {', '.join(platforms)}")
    # Once, against every arch this build will visit: a name one of them lacks
    # is ordinary, a name none of them carries is a typo.
    reject_unknown_runtimes(platforms, only)
    pto_isa_root_for_metadata: Optional[str] = None
    pto_isa_runtime_keys: list[str] = []

    # Onboard hosts embed the pinned ISA headers. Resolve once for metadata;
    # RuntimeBuilder passes the path to CMake as -DPTO_ISA_ROOT=.
    if any(platform_embeds_pto_isa(p) for p in platforms):
        from simpler_setup.pto_isa import ensure_pto_isa_root  # noqa: PLC0415

        pto_isa_root_for_metadata = ensure_pto_isa_root(verbose=True)

    # libcpu_sim_context.so is process-global (not per arch/variant), so build
    # it once before iterating platforms. Under a sanitizer, RuntimeCompiler
    # pins every host consumer to GCC 15. It is needed only for sim platforms.
    if platforms:
        sim_platforms = [p for p in platforms if parse_platform(p)[1] == "sim"]
        if sim_platforms:
            logger.info("Building cpu_sim_context (process-global)...")
            try:
                RuntimeBuilder(platform=sim_platforms[0]).ensure_sim_context(build=True)
            except Exception as e:
                logger.error(f"Failed to build cpu_sim_context: {e}")
                raise

    # Collect all (platform, runtime_name) tasks to run in parallel
    tasks: list[tuple[str, str]] = []
    for platform in platforms:
        arch, variant = parse_platform(platform)
        runtimes = _platform_runtimes(platform, arch, only)
        if not runtimes:
            continue

        for runtime_name in runtimes:
            tasks.append((platform, runtime_name))
            if platform_embeds_pto_isa(platform):
                from simpler_setup.pto_isa import pto_isa_runtime_artifact_key  # noqa: PLC0415

                pto_isa_runtime_keys.append(pto_isa_runtime_artifact_key(arch, variant, runtime_name))

    def _build_runtime(platform: str, runtime_name: str) -> None:
        try:
            builder = RuntimeBuilder(platform=platform)
        except (ValueError, FileNotFoundError) as e:
            logger.warning(f"  {platform}: cannot initialize builder: {e}")
            return

        logger.info(f"  Building {platform}/{runtime_name}...")
        # Process-global helper libraries are pre-built before runtime tasks.
        builder.get_binaries(
            runtime_name,
            build=True,
            build_shared=False,
            profiling_config=profiling_config,
        )

    with ThreadPoolExecutor(max_workers=len(tasks) or 1) as executor:
        futures = {executor.submit(_build_runtime, p, r): (p, r) for p, r in tasks}
        for future in as_completed(futures):
            platform, runtime_name = futures[future]
            try:
                future.result()
            except Exception as e:
                logger.error(f"  Failed to build {platform}/{runtime_name}: {e}")
                executor.shutdown(wait=True, cancel_futures=True)
                raise

        # No device-side deployment step here. The dispatcher SO is uploaded
        # into the main aicpu_scheduler at runtime, on the first
        # DeviceRunnerBase::ensure_aicpu_runtime_registered call, via
        # LoadAicpuOp::BootstrapDispatcher (see src/common/aicpu_loader/host/load_aicpu_op.cpp
        # and src/common/aicpu_loader/device/aicpu_dispatcher.h for architecture).

    if pto_isa_root_for_metadata is not None:
        from simpler_setup.pto_isa import write_pto_isa_build_metadata  # noqa: PLC0415

        write_pto_isa_build_metadata(lib_dir, pto_isa_root_for_metadata, pto_isa_runtime_keys)


def main():
    parser = argparse.ArgumentParser(description="Pre-build runtime binaries for available platforms")
    parser.add_argument(
        "--lib-dir",
        type=Path,
        default=PROJECT_ROOT / "build" / "lib",
        help="Output directory for final binaries (default: build/lib/)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT_ROOT / "build" / "cache",
        help="Persistent cmake build directory (default: build/cache/)",
    )
    parser.add_argument(
        "--platforms",
        nargs="*",
        help="Platforms to build (default: auto-detect)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List buildable platforms and exit",
    )
    parser.add_argument(
        "--runtime",
        action="append",
        default=None,
        metavar="NAME",
        help=(
            "Build only this runtime, repeatable. Overrides BUILD_BY_DEFAULT, "
            "so it is how a runtime that stays out of the default set gets "
            "built. Also readable as SIMPLER_BUILD_RUNTIMES."
        ),
    )
    parser.add_argument(
        "--sanitizer",
        default="none",
        help=(
            f"Compiler sanitizer for host-compiled targets. Preset "
            f"({'/'.join(SANITIZER_PRESETS)}) or a raw -fsanitize token list. "
            "Default: none. asan/tsan are mutually exclusive (separate builds)."
        ),
    )
    parser.add_argument("--profiling-dfx", type=int, choices=(0, 1), default=None)
    parser.add_argument("--profiling-orch", type=int, choices=(0, 1), default=None)
    parser.add_argument("--profiling-sched", type=int, choices=(0, 1), default=None)
    parser.add_argument("--profiling-tensormap", type=int, choices=(0, 1), default=None)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(message)s",
    )

    if args.list:
        platforms = detect_buildable_platforms()
        if platforms:
            print("Buildable platforms:")
            for p in platforms:
                arch, variant = parse_platform(p)
                runtimes = discover_runtimes(arch)
                opt_in = [name for name in runtimes if not runtime_builds_by_default(arch, name)]
                shown = [f"{name} (names it to build)" if name in opt_in else name for name in runtimes]
                print(f"  {p}: {', '.join(shown) or '(no runtimes)'}")
        else:
            print("No buildable platforms detected")
        return

    build_all(
        lib_dir=args.lib_dir,
        cache_dir=args.cache_dir,
        platforms=args.platforms,
        sanitizer=args.sanitizer,
        only=args.runtime,
        profiling_config=_profiling_config(
            {
                "SIMPLER_DFX": args.profiling_dfx,
                "SIMPLER_ORCH_PROFILING": args.profiling_orch,
                "SIMPLER_SCHED_PROFILING": args.profiling_sched,
                "SIMPLER_TENSORMAP_PROFILING": args.profiling_tensormap,
            }
        ),
    )


if __name__ == "__main__":
    try:
        main()
    except _MissingRuntimeConfig as exc:
        sys.exit(str(exc))
