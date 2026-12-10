# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import logging
import multiprocessing
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional, Union

from simpler import env_manager

from .environment import PROJECT_ROOT
from .toolchain import Aarch64GxxToolchain, CCECToolchain, GxxToolchain, Toolchain

logger = logging.getLogger(__name__)


def place_binary(
    src: Union[str, Path], dest: Union[str, Path], post_process: Optional[Callable[[Path], None]] = None
) -> Path:
    """Copy `src` over `dest` atomically, preserving metadata.

    `shutil.copy2` alone truncates and rewrites the destination in place, which
    corrupts the mapping of any process that already has `dest` dlopened — the
    fault surfaces later, as a SIGSEGV inside the dynamic linker on an unrelated
    dlopen or at interpreter exit, far from the rewrite. Writing a sibling
    temporary and renaming leaves the old inode intact for those processes while
    new dlopens pick up the replacement.

    `post_process` runs on the staged copy, before it becomes visible under
    `dest`; a step that rewrites the artifact (`strip`) must go there rather than
    run against `dest` afterwards, or it reintroduces the in-place rewrite.

    The temporary is created in `dest`'s directory so the rename stays within one
    filesystem, which is what makes it atomic.
    """
    src_path = Path(src)
    dest_path = Path(dest)
    fd, staged_name = tempfile.mkstemp(dir=str(dest_path.parent), prefix=f".{dest_path.name}.", suffix=".tmp")
    os.close(fd)
    staged = Path(staged_name)
    try:
        shutil.copy2(src_path, staged)
        os.chmod(staged, os.stat(src_path).st_mode & 0o7777)
        if post_process is not None:
            post_process(staged)
        os.replace(staged, dest_path)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    return dest_path


class BuildTarget:
    """CMake build target: composes a Toolchain with a source directory and output name.

    Used by RuntimeCompiler for CMake-based multi-file compilation.
    """

    def __init__(self, toolchain: Toolchain, root_dir: str, binary_name: str):
        self.toolchain = toolchain
        self._root_dir = os.path.abspath(root_dir)
        self._binary_name = binary_name

    def get_root_dir(self) -> str:
        return self._root_dir

    def get_binary_name(self) -> str:
        return self._binary_name

    def gen_cmake_args(
        self,
        include_dirs: list[str],
        source_dirs: list[str],
        sanitizers: str = "",
        cmake_defines: Optional[dict[str, str]] = None,
    ) -> list[str]:
        """Generate CMake arguments list from toolchain args + custom directories."""
        inc = ";".join(os.path.abspath(d) for d in include_dirs)
        src = ";".join(os.path.abspath(d) for d in source_dirs)
        args = self.toolchain.get_cmake_args() + [
            f"-DCUSTOM_INCLUDE_DIRS={inc}",
            f"-DCUSTOM_SOURCE_DIRS={src}",
        ]
        if cmake_defines:
            for key, value in sorted(cmake_defines.items()):
                args.append(f"-D{key}={value}")
        # Every target loads shared project CMake modules through this stable path
        # rather than paths relative to each target directory. Device toolchains need
        # it too: they read cmake/profiling_config.cmake for the generated profiling
        # header, and the four profiling macros must hold the same value in every
        # target of a platform — SIMPLER_DFX adds fields to a struct the host and the
        # AICPU both compile.
        args.append(f"-DSIMPLER_CMAKE_DIR={PROJECT_ROOT / 'cmake'}")
        # Sanitizers only apply to host-compiled targets — device toolchains
        # (ccec, aarch64 cross) run on the NPU and can't carry a host sanitizer
        # runtime.
        if sanitizers and self.toolchain.is_host:
            args.append(f"-DSIMPLER_SANITIZERS={sanitizers}")
        if logger.isEnabledFor(logging.DEBUG):
            args.append("--log-level=VERBOSE")
        return args


class RuntimeCompiler:
    """
    Runtime compiler for compiling runtime binaries for multiple target platforms.

    Supports three target types:
    1. aicore - AICore accelerator kernels
    2. aicpu - AICPU device task scheduler
    3. host - Host runtime library

    Platform determines which toolchains and CMake directories are used:
    - "a2a3": ccec for aicore, aarch64 cross-compiler for aicpu, gcc for host
    - "a2a3sim": all use host gcc/g++ (builds host-compatible .so files)

    Use get_instance() to get a cached instance per platform and sanitizer
    configuration.
    """

    _instances = {}

    # Comma-separated `-fsanitize` tokens for host targets, set once by
    # build_runtimes.build_all() at install time (default "" = no sanitizer).
    # Only host toolchains honor it; see BuildTarget.gen_cmake_args.
    _sanitizers = ""

    @classmethod
    def get_instance(cls, platform: str = "a2a3") -> "RuntimeCompiler":
        """Get or create an instance for the platform/sanitizer combination."""
        cache_key = (platform, cls._sanitizers)
        if cache_key not in cls._instances:
            cls._instances[cache_key] = cls(platform)
        return cls._instances[cache_key]

    def __init__(self, platform: str = "a2a3"):
        self.platform = platform
        self.project_root = PROJECT_ROOT
        # Pin-resolved pto-isa checkout path when this platform's host embeds
        # pto-isa headers; None otherwise. Passed to CMake as -DPTO_ISA_ROOT=
        # by RuntimeBuilder (#1403) — never via os.environ.
        self.pto_isa_root: Optional[str] = None

        # Map platform name to architecture path
        if platform == "a2a3":
            self.platform_dir = self.project_root / "src" / "a2a3" / "platform" / "onboard"
        elif platform == "a2a3sim":
            self.platform_dir = self.project_root / "src" / "a2a3" / "platform" / "sim"
        elif platform == "a5":
            self.platform_dir = self.project_root / "src" / "a5" / "platform" / "onboard"
        elif platform == "a5sim":
            self.platform_dir = self.project_root / "src" / "a5" / "platform" / "sim"
        elif platform == "wsesim":
            self.platform_dir = self.project_root / "src" / "wse" / "platform" / "sim"
        else:
            raise ValueError(f"Unknown platform: {platform}. Supported: a2a3, a2a3sim, a5, a5sim, wsesim")

        if not self.platform_dir.is_dir():
            raise ValueError(f"Platform '{platform}' not found at {self.platform_dir}")

        if platform == "a2a3":
            self._init_a2a3()
        elif platform == "a2a3sim":
            self._init_a2a3sim()
        elif platform == "a5":
            self._init_a5()
        elif platform == "a5sim":
            self._init_a5sim()
        elif platform == "wsesim":
            self._init_wsesim()
        else:
            raise ValueError(f"Unknown platform: {platform}. Supported: a2a3, a2a3sim, a5, a5sim, wsesim")

    def _init_a2a3(self):
        """Initialize toolchains for real a2a3 hardware."""
        env_manager.ensure("ASCEND_HOME_PATH")
        # a2a3 onboard host_runtime hard-depends on pto-isa headers + CANN-9.0
        # aclnn symbols for the SDMA provider. Resolve the pinned managed
        # checkout once; RuntimeBuilder passes it to CMake as -DPTO_ISA_ROOT=
        # (#1403 — do not smuggle via os.environ).
        from simpler_setup.pto_isa import ensure_pto_isa_root  # noqa: PLC0415

        self.pto_isa_root = ensure_pto_isa_root(verbose=True)

        # AICore: Bisheng CCE compiler
        ccec = CCECToolchain(platform="a2a3")
        self.aicore_target = BuildTarget(ccec, str(self.platform_dir / "aicore"), "aicore_kernel.o")

        # AICPU: aarch64 cross-compiler
        aarch64 = Aarch64GxxToolchain()
        self.aicpu_target = BuildTarget(aarch64, str(self.platform_dir / "aicpu"), "libaicpu_kernel.so")

        # Under a sanitizer, every host consumer (onboard, sim, and global
        # helper SOs) must use the same GCC sanitizer runtime.
        self._ensure_host_compilers()
        host_gxx = GxxToolchain(prefer_g15=bool(self._sanitizers))
        self.host_target = BuildTarget(host_gxx, str(self.platform_dir / "host"), "libhost_runtime.so")

    def _init_a2a3sim(self):
        """Initialize toolchains for simulation platform.
        All targets use host gcc/g++ with platform-specific CMake dirs.
        No Ascend SDK required.
        """
        self._ensure_host_compilers()
        # Under a sanitizer, match the sim kernels' g++-15 so every host .so
        # shares one sanitizer runtime (see GxxToolchain prefer_g15).
        gxx = GxxToolchain(prefer_g15=bool(self._sanitizers))

        self.aicore_target = BuildTarget(gxx, str(self.platform_dir / "aicore"), "libaicore_kernel.so")
        self.aicpu_target = BuildTarget(gxx, str(self.platform_dir / "aicpu"), "libaicpu_kernel.so")
        self.host_target = BuildTarget(gxx, str(self.platform_dir / "host"), "libhost_runtime.so")

    def _init_a5(self):
        """Initialize toolchains for real a5 hardware."""
        env_manager.ensure("ASCEND_HOME_PATH")
        # a5 onboard always embeds the PTO-ISA SDMA workspace. Use the pinned
        # managed checkout so build metadata and load-time validation match
        # the headers compiled into host_runtime (#1351, #1403).
        from simpler_setup.pto_isa import ensure_pto_isa_root  # noqa: PLC0415

        self.pto_isa_root = ensure_pto_isa_root(verbose=True)

        # AICore: Bisheng CCE compiler with A5 platform
        ccec = CCECToolchain(platform="a5")
        self.aicore_target = BuildTarget(ccec, str(self.platform_dir / "aicore"), "aicore_kernel.o")

        # AICPU: aarch64 cross-compiler
        aarch64 = Aarch64GxxToolchain()
        self.aicpu_target = BuildTarget(aarch64, str(self.platform_dir / "aicpu"), "libaicpu_kernel.so")

        # Under a sanitizer, every host consumer (onboard, sim, and global
        # helper SOs) must use the same GCC sanitizer runtime.
        self._ensure_host_compilers()
        host_gxx = GxxToolchain(prefer_g15=bool(self._sanitizers))
        self.host_target = BuildTarget(host_gxx, str(self.platform_dir / "host"), "libhost_runtime.so")

    def _init_a5sim(self):
        """Initialize toolchains for A5 simulation platform.
        All targets use host gcc/g++ with platform-specific CMake dirs.
        No Ascend SDK required.
        """
        self._ensure_host_compilers()
        # Under a sanitizer, match the sim kernels' g++-15 so every host .so
        # shares one sanitizer runtime (see GxxToolchain prefer_g15).
        gxx = GxxToolchain(prefer_g15=bool(self._sanitizers))

        self.aicore_target = BuildTarget(gxx, str(self.platform_dir / "aicore"), "libaicore_kernel.so")
        self.aicpu_target = BuildTarget(gxx, str(self.platform_dir / "aicpu"), "libaicpu_kernel.so")
        self.host_target = BuildTarget(gxx, str(self.platform_dir / "host"), "libhost_runtime.so")

    def _init_wsesim(self):
        """Initialize the WSE Host and PE simulator components."""
        self._ensure_host_compilers()
        gxx = GxxToolchain(prefer_g15=bool(self._sanitizers))
        self.aicpu_target = None
        self.host_target = BuildTarget(gxx, str(self.platform_dir / "host"), "libhost_runtime.so")
        self.aicore_target = BuildTarget(gxx, str(self.platform_dir / "aicore"), "libaicore_kernel.so")

    def _ensure_host_compilers(self):
        if not self._find_executable("gcc"):
            raise FileNotFoundError("Host C compiler not found: gcc. Please install gcc.")
        if not self._find_executable("g++"):
            raise FileNotFoundError("Host C++ compiler not found: g++. Please install g++.")

    @staticmethod
    def _find_executable(name: str) -> bool:
        """Whether ``name`` resolves to an executable (absolute path or on PATH).

        ``shutil.which`` is used (in-process) rather than spawning ``which``:
        under a sanitizer the test process runs with ``LD_PRELOAD=lib{a,t}san.so``
        and the preloaded runtime can abort an uninstrumented ``which`` child,
        which would otherwise make this falsely report the compiler missing.
        ``shutil.which`` already handles abs/relative paths and the X_OK check.
        """
        return shutil.which(name) is not None

    def compile(
        self,
        target_platform: str,
        include_dirs: list[str],
        source_dirs: list[str],
        build_dir: Optional[str] = None,
        output_dir: Optional[Union[str, Path]] = None,
        dispatcher_dest: Optional[Union[str, Path]] = None,
        sdma_warmup_dest: Optional[Union[str, Path]] = None,
        cmake_defines: Optional[dict[str, str]] = None,
    ) -> Union[bytes, Path]:
        """
        Compile binary for the specified target platform.

        Args:
            target_platform: Target platform ("aicore", "aicpu", or "host")
            include_dirs: List of include directory paths
            source_dirs: List of source directory paths
            build_dir: The directory path for compiling. When None, use a temporal path.
            output_dir: Directory to copy the final binary into. When set, returns Path.
                        When None, returns bytes (backward-compatible).
            dispatcher_dest: Directory to stage libsimpler_aicpu_dispatcher.so into.
                        Only consumed when target_platform == 'aicpu' (the aicpu
                        CMakeLists builds the dispatcher target as a side product).
                        When None, the dispatcher SO is not exported. Used by
                        runtime_builder to share one dispatcher SO across all
                        runtimes for a given arch.
            sdma_warmup_dest: Directory to stage sdma_warmup_kernel.o into. Only
                        consumed when target_platform == 'aicore' (the aicore
                        CMakeLists builds the vector-only warmup ELF as a side
                        product). When None, or when the arch does not build the
                        warmup ELF at all, nothing is exported. On A5 this also
                        stages ccu_event_trigger.o beside the host runtime.
            cmake_defines: Additional CMake cache definitions for this target.

        Returns:
            If output_dir is set: Path to the compiled binary in output_dir.
            If output_dir is None: Compiled binary data as bytes.

        Raises:
            ValueError: If target platform is invalid
            RuntimeError: If CMake or Make fails
            FileNotFoundError: If output binary not found
        """
        if target_platform == "aicore":
            target = self.aicore_target
        elif target_platform == "aicpu":
            if self.aicpu_target is None:
                raise ValueError(f"{self.platform} has no AICPU runtime component")
            target = self.aicpu_target
        elif target_platform == "host":
            target = self.host_target
        else:
            raise ValueError(f"Invalid target platform: {target_platform}. Must be 'aicore', 'aicpu', or 'host'.")

        cmake_args = target.gen_cmake_args(
            include_dirs,
            source_dirs,
            sanitizers=self._sanitizers,
            cmake_defines=cmake_defines,
        )
        cmake_source_dir = target.get_root_dir()
        binary_name = target.get_binary_name()
        platform = target_platform.upper()

        def _build(actual_build_dir: str) -> Union[bytes, Path]:
            binary_path = self._run_compilation(
                cmake_source_dir,
                cmake_args,
                binary_name,
                platform=platform,
                build_dir=actual_build_dir,
            )
            # Stage the AICPU dispatcher SO into the per-arch shared directory
            # provided by runtime_builder. The dispatcher has no runtime-specific
            # code (same source under any RUNTIME_NAME), so one copy per arch
            # serves every runtime variant — the path is later surfaced through
            # RuntimeBinaries.dispatcher_path. Only fires when the aicpu cmake
            # build actually produced the dispatcher SO as a side product.
            if target_platform == "aicpu" and dispatcher_dest is not None:
                dispatcher_name = "libsimpler_aicpu_dispatcher.so"
                dispatcher_so = Path(actual_build_dir) / dispatcher_name
                if dispatcher_so.is_file():
                    dest_dir = Path(dispatcher_dest)
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    dest_dispatcher = dest_dir / dispatcher_name
                    # Cross-arch strip: aicpu .so is aarch64 even on x86 host;
                    # GNU strip 2.38 on Ubuntu 22.04 cannot read it. Prefer
                    # llvm-strip (multi-arch) when available.
                    strip_bin = shutil.which("llvm-strip") or shutil.which("aarch64-linux-gnu-strip") or "strip"

                    def _strip(staged: Path, strip_bin: str = strip_bin) -> None:
                        # strip_bin is selected only from the trusted host toolchain.
                        subprocess.run([strip_bin, "-s", str(staged)], check=True)  # noqa: S603

                    place_binary(dispatcher_so, dest_dispatcher, post_process=_strip)
            # Stage the vector-only SDMA warmup ELF the same way: it has no
            # runtime-specific code either, so one copy per arch serves every
            # runtime and the path is surfaced through
            # RuntimeBinaries.sdma_warmup_path. Absent whenever the arch's aicore
            # CMakeLists does not build it (or PTO_ISA_ROOT was unset), which the
            # host launcher degrades on rather than failing.
            if target_platform == "aicore" and sdma_warmup_dest is not None:
                warmup_name = "sdma_warmup_kernel.o"
                warmup_obj = Path(actual_build_dir) / warmup_name
                if warmup_obj.is_file():
                    dest_dir = Path(sdma_warmup_dest)
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    place_binary(warmup_obj, dest_dir / warmup_name)
            if output_dir is not None:
                od = Path(output_dir)
                od.mkdir(parents=True, exist_ok=True)
                dest = od / binary_name
                place_binary(binary_path, dest)
                if target_platform == "host" and self.platform == "a5":
                    trigger = Path(actual_build_dir) / "ccu_event_trigger.o"
                    place_binary(trigger, od / trigger.name)
                    topo_fallback = Path(cmake_source_dir) / "aicpu_cpu_topo_fallback.json"
                    place_binary(topo_fallback, od / topo_fallback.name)
                    if (cmake_defines or {}).get("SIMPLER_RUNTIME_NAME") == "host_build_graph_aicpu":
                        profile = Path(cmake_source_dir) / "hbg_aicpu_cpu_topo_fallback.json"
                        place_binary(profile, od / profile.name)
                return dest
            else:
                with open(binary_path, "rb") as f:
                    return f.read()

        if build_dir is None:
            with tempfile.TemporaryDirectory(prefix=f"{platform.lower()}_build_", dir="/tmp") as tmp_dir:
                return _build(tmp_dir)
        else:
            platform_build_dir = Path(os.path.realpath(build_dir)) / f"{platform.lower()}"
            os.makedirs(platform_build_dir, exist_ok=True)
            return _build(str(platform_build_dir))

    def _run_build_step(
        self,
        cmd: list[str],
        cwd: str,
        platform: str,
        step_name: str,
    ) -> None:
        """Run a single build step (CMake or Make) with logging and error handling.

        Args:
            cmd: Command and arguments
            cwd: Working directory
            platform: Platform name for logging
            step_name: Step name for logging (e.g., "CMake", "Make")

        Raises:
            RuntimeError: If the step fails or executable not found
        """
        logger.info(f"[{platform}] Running {step_name}...")
        logger.debug(f"  Working directory: {cwd}")
        logger.debug(f"  Command: {' '.join(cmd)}")

        try:
            result = subprocess.run(cmd, cwd=cwd, check=False, capture_output=True, text=True)

            if result.stdout and logger.isEnabledFor(10):  # DEBUG = 10
                logger.debug(f"[{platform}] {step_name} stdout:")
                logger.debug(result.stdout)
            if result.stderr and logger.isEnabledFor(10):
                logger.debug(f"[{platform}] {step_name} stderr:")
                logger.debug(result.stderr)

            if result.returncode != 0:
                self._log_failed_build_output(platform, step_name, result)
                raise RuntimeError(f"{step_name} failed for {platform} with exit code {result.returncode}")
        except FileNotFoundError:
            raise RuntimeError(f"{step_name} not found. Please install {step_name}.")

    @staticmethod
    def _log_failed_build_output(platform: str, step_name: str, result: subprocess.CompletedProcess) -> None:
        """Emit captured build output at ERROR level so failures are visible by default."""
        logger.error(f"[{platform}] {step_name} failed with exit code {result.returncode}")

        if result.stdout:
            logger.error(f"[{platform}] {step_name} stdout:\n{result.stdout.rstrip()}")
        if result.stderr:
            logger.error(f"[{platform}] {step_name} stderr:\n{result.stderr.rstrip()}")
        if not result.stdout and not result.stderr:
            logger.error(f"[{platform}] {step_name} produced no stdout/stderr output")

    def _run_compilation(
        self,
        cmake_source_dir: str,
        cmake_args: list[str],
        binary_name: str,
        platform: str = "AICore",
        build_dir: Optional[str] = None,
    ) -> Path:
        """
        Run CMake configuration and Make build.

        Args:
            cmake_source_dir: Path to CMake source directory
            cmake_args: CMake command-line arguments
            binary_name: Name of output binary
            platform: Platform name for logging
            build_dir: Build directory path

        Returns:
            Path to compiled binary within the build directory.

        Raises:
            RuntimeError: If CMake or Make fails
            FileNotFoundError: If output binary not found
        """
        if build_dir is None:
            raise ValueError("build_dir must be set")

        cmake_cmd = [
            "cmake",
            cmake_source_dir,
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        ] + cmake_args
        try:
            self._run_build_step(cmake_cmd, build_dir, platform, "CMake configuration")
        except RuntimeError as exc:
            # Persistent CMake cache dirs under build/cache can become invalid when the
            # selected compiler or command-line cache entries change. In that case, wipe
            # the target build dir and retry once with a clean configure.
            build_path = Path(build_dir)
            if not any(build_path.iterdir()):
                raise
            logger.warning(
                "[%s] CMake configuration failed in cached build dir %s; clearing cache and retrying once",
                platform,
                build_dir,
            )
            shutil.rmtree(build_path)
            build_path.mkdir(parents=True, exist_ok=True)
            try:
                self._run_build_step(cmake_cmd, build_dir, platform, "CMake configuration")
            except RuntimeError:
                raise exc

        build_cmd = [
            "cmake",
            "--build",
            ".",
            "--parallel",
            str(min(multiprocessing.cpu_count(), 32)),
        ]
        if logger.isEnabledFor(logging.DEBUG):
            build_cmd.append("--verbose")
        self._run_build_step(build_cmd, build_dir, platform, "Build")

        # Return the path to the compiled binary
        binary_path = Path(build_dir) / binary_name
        if not binary_path.is_file():
            raise FileNotFoundError(
                f"Compiled binary not found: {binary_path}. Expected output file name: {binary_name}"
            )

        return binary_path

    def _sanitizer_cmake_args(self) -> list[str]:
        """Sanitizer defines for standalone host helper SOs such as sim_context.

        These are always host-compiled (g++), so they follow the host runtime's
        instrumentation; cmake/sanitizers.cmake reads both defines.
        """
        if not self._sanitizers:
            return []
        return [
            f"-DSIMPLER_SANITIZERS={self._sanitizers}",
            f"-DSIMPLER_CMAKE_DIR={PROJECT_ROOT / 'cmake'}",
        ]

    def compile_sim_context(
        self,
        build_dir: Optional[str] = None,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Union[bytes, Path]:
        """Compile the standalone libcpu_sim_context.so (sim platforms only).

        This library contains the per-device CPU simulation context functions
        (pto_cpu_sim_get_shared_storage, etc.) that must be loaded with
        RTLD_GLOBAL for PTO ISA kernel SOs to find via dlsym(RTLD_DEFAULT).
        """
        if not self.platform.endswith("sim"):
            raise ValueError(f"compile_sim_context is only for sim platforms, got {self.platform}")

        cmake_source_dir = str(self.project_root / "src" / "common" / "platform" / "sim" / "sim_context")
        binary_name = "libcpu_sim_context.so"
        cmake_args = self.host_target.toolchain.get_cmake_args() + self._sanitizer_cmake_args()

        def _build(actual_build_dir: str) -> Union[bytes, Path]:
            binary_path = self._run_compilation(
                cmake_source_dir,
                cmake_args,
                binary_name,
                platform="SIM_CONTEXT",
                build_dir=actual_build_dir,
            )
            if output_dir is not None:
                od = Path(output_dir)
                od.mkdir(parents=True, exist_ok=True)
                dest = od / binary_name
                place_binary(binary_path, dest)
                return dest
            else:
                with open(binary_path, "rb") as f:
                    return f.read()

        if build_dir is None:
            with tempfile.TemporaryDirectory(prefix="sim_context_build_", dir="/tmp") as tmp_dir:
                return _build(tmp_dir)
        else:
            ctx_build_dir = Path(os.path.realpath(build_dir)) / "sim_context"
            os.makedirs(ctx_build_dir, exist_ok=True)
            return _build(str(ctx_build_dir))
