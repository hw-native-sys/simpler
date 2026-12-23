# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kernel-mode C ABI driven through a real loaded host runtime.

The class-level tests cover the state machines in isolation; these cover the
glue no other test reaches — argument validation as the loaded component
actually performs it, and, on hardware, the bring-up and teardown of a real
kernel context.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_PROBE_MODULE = "tests.ut.py.hardware.test_kernel_mode_c_api"

PTO_RUNTIME_ERR_INTERNAL = -1000
PTO_RUNTIME_ERR_UNSUPPORTED = -1001
PTO_RUNTIME_ERR_INVALID_STATE = -1003
PTO_RUNTIME_ERR_INVALID_ARGUMENT = -1004

_ARCHES = ("a2a3", "a5")
_RUNTIMES = ("host_build_graph", "tensormap_and_ringbuffer")
_SIM_CASES = [pytest.param(arch, runtime, id=f"{arch}-sim-{runtime}") for arch in _ARCHES for runtime in _RUNTIMES]
# These lifecycle fault cases include TMR-specific callable device uploads.
# Per-invocation preparation below independently exercises both runtimes.
_KERNEL_CAPABLE_RUNTIMES = ("tensormap_and_ringbuffer",)
_ONBOARD_CASES = [
    pytest.param(
        arch,
        runtime,
        id=f"{arch}-onboard-{runtime}",
        marks=[pytest.mark.requires_hardware, pytest.mark.platforms([arch])],
    )
    for arch in _ARCHES
    for runtime in _KERNEL_CAPABLE_RUNTIMES
]


@pytest.fixture(scope="module")
def kernel_close_faults(tmp_path_factory):
    if (prepared := os.environ.get("SIMPLER_UT_FIXTURE_DIR")) is not None:
        library = Path(prepared) / "kernel_close_faults.so"
        if not library.is_file():
            raise FileNotFoundError(library)
        return library
    return _build_kernel_close_faults(tmp_path_factory.mktemp("kernel-close-faults") / "faults.so")


def _build_kernel_close_faults(output):
    subprocess.run(
        [
            "c++",
            "-shared",
            "-fPIC",
            "-I" + str(_PROJECT_ROOT / "src/common/log/include"),
            str(Path(__file__).resolve().parents[1] / "kernel_close_faults.cpp"),
            "-ldl",
            "-o",
            str(output),
        ],
        check=True,
    )
    return output


@pytest.fixture(scope="module")
def fake_rts(tmp_path_factory):
    return _build_fake_rts(tmp_path_factory.mktemp("kernel-fake-rts"))


def _build_fake_rts(directory: Path, *, missing: str | None = None) -> Path:
    fake = directory / "fake_rts.so"
    flags = []
    if missing is not None:
        exports = directory / "exports.map"
        exports.write_text(f"{{ local: {missing}; }};\n")
        flags.append(f"-Wl,--version-script={exports}")
    subprocess.run(
        [
            "c++",
            "-shared",
            "-fPIC",
            *flags,
            str((Path(__file__).resolve().parents[1] / "support") / "kernel_close_fake_rts.cpp"),
            "-ldl",
            "-o",
            str(fake),
        ],
        check=True,
    )
    return fake


def _run_fault_shim_probe(code: str, *preloads: Path) -> None:
    env = dict(os.environ, LD_PRELOAD=os.pathsep.join(map(str, preloads)))
    code = f"from {_PROBE_MODULE} import _require_assertions_enabled\n_require_assertions_enabled()\n{code}"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(f"Fault shim exited with {result.returncode}\n{result.stdout}{result.stderr}")


def test_close_fault_shim_rejects_python_optimize(monkeypatch):
    monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    with pytest.raises(AssertionError, match="__debug__=True"):
        _run_fault_shim_probe("assert False")


@pytest.mark.skipif(sys.platform != "linux", reason="LD_PRELOAD interposition requires Linux")
def test_close_fault_shim_binds_local_acl(kernel_close_faults, fake_rts):
    """The Worker loads its runtime and the ACL dependency with RTLD_LOCAL."""
    local = f"""
import ctypes
sdk = ctypes.CDLL({str(fake_rts)!r}, mode=ctypes.RTLD_LOCAL)
shim = ctypes.CDLL(None)
shim.bind_test_acl.argtypes = [ctypes.c_void_p]
assert shim.bind_test_acl(sdk._handle) == 0
assert shim.aclInit(None) == 0
assert shim.aclrtSetDevice(7) == 0
assert shim.aclrtResetDevice(7) == 0
assert shim.reset_call_count() == 1
assert sdk.sdk_reset_call_count() == 1
"""
    _run_fault_shim_probe(local, kernel_close_faults)


@pytest.mark.skipif(sys.platform != "linux", reason="LD_PRELOAD interposition requires Linux")
@pytest.mark.parametrize("missing", ["aclInit", "aclrtSetDevice", "aclrtResetDevice", "rtDeviceReset"])
def test_close_fault_shim_rejects_incomplete_sdk(kernel_close_faults, tmp_path, missing):
    sdk = _build_fake_rts(tmp_path, missing=missing)
    code = f"""
import ctypes
sdk = ctypes.CDLL({str(sdk)!r}, mode=ctypes.RTLD_LOCAL)
shim = ctypes.CDLL(None)
shim.bind_test_acl.argtypes = [ctypes.c_void_p]
assert shim.bind_test_acl(sdk._handle) == -1
"""
    _run_fault_shim_probe(code, kernel_close_faults)


@pytest.mark.skipif(sys.platform != "linux", reason="LD_PRELOAD interposition requires Linux")
def test_close_fault_shim_rejects_unbound_reset(kernel_close_faults):
    code = """
import ctypes
shim = ctypes.CDLL(None)
assert shim.aclrtResetDevice(7) == -4323
assert shim.rtDeviceReset(7) == -4323
"""
    _run_fault_shim_probe(code, kernel_close_faults)


@pytest.mark.skipif(sys.platform != "linux", reason="LD_PRELOAD interposition requires Linux")
@pytest.mark.parametrize("delegated", [False, True])
def test_close_fault_shim_tracks_owner_operations(kernel_close_faults, fake_rts, tmp_path, delegated):
    """An SDK may re-enter interposed RT operations internally."""
    owner = tmp_path / "fake_owner.so"
    subprocess.run(
        [
            "c++",
            "-shared",
            "-fPIC",
            str((Path(__file__).resolve().parents[1] / "support") / "kernel_close_fake_owner.cpp"),
            "-o",
            str(owner),
        ],
        check=True,
    )
    entry = "aclrtResetDevice" if delegated else "rtDeviceReset"
    code = f"""
import ctypes
lib = ctypes.CDLL(None)
lib.set_delegated_free({int(delegated)})
lib.arm_acl_guard()
assert lib.rtDeviceReset(0) == -4322
assert lib.sdk_reset_call_count() == 0
assert lib.acl_call_count(5) == 1
lib.disarm_acl_guard()
assert lib.rtDeviceReset(0) == 0
assert lib.sdk_reset_call_count() == 1
assert lib.acl_call_count(5) == 1
lib.arm_reset_failures(1)
assert lib.{entry}(0) == -4321
assert lib.reset_call_count() == 1
assert lib.sdk_reset_call_count() == 1
assert lib.{entry}(0) == 0
assert lib.reset_call_count() == 2, lib.reset_call_count()
assert lib.sdk_reset_call_count() == 2
for kind, destroy in ((2, lib.aclrtDestroyEvent), (4, lib.rtFree)):
    destroy.argtypes = [ctypes.c_void_p]
    lib.arm_destroy_failure_after(kind, 0)
    assert destroy(0x1000) == -4321
    assert lib.failed_destroy_retry_attempts() == 1
    assert lib.failed_destroy_retry_successes() == 0
    assert destroy(0x2000) == 0
    assert lib.failed_destroy_retry_attempts() == 1
    assert lib.failed_destroy_retry_successes() == 0
    assert destroy(0x1000) == 0
    assert lib.failed_destroy_retry_attempts() == 2, lib.failed_destroy_retry_attempts()
    assert lib.failed_destroy_retry_successes() == 1
owner = ctypes.CDLL({str(owner)!r})
owner.owner_free.argtypes = [ctypes.c_void_p]
lib.bind_test_owner.argtypes = [ctypes.c_void_p]
assert lib.bind_test_owner(ctypes.cast(owner.owner_free, ctypes.c_void_p)) == 0
lib.sdk_internal_free.argtypes = [ctypes.c_void_p]
lib.arm_destroy_failure_after(4, 0)
assert lib.sdk_internal_free(0x1000) == 0
assert lib.failed_destroy_retry_attempts() == 0
assert owner.owner_free(0x1000) == -4321
assert lib.failed_destroy_retry_attempts() == 1
assert lib.sdk_internal_free(0x1000) == 0
assert lib.failed_destroy_retry_attempts() == 1
assert owner.owner_free(0x1000) == 0
assert lib.failed_destroy_retry_attempts() == 2
assert lib.failed_destroy_retry_successes() == 1
assert lib.sdk_internal_free(0x1000) == 0
assert lib.failed_destroy_retry_attempts() == 2
assert lib.failed_destroy_retry_successes() == 1
# A genuine repeated owner release must still be counted after success.
assert owner.owner_free(0x1000) == 0
assert lib.failed_destroy_retry_attempts() == 3
assert lib.failed_destroy_retry_successes() == 2
lib.arm_capture_query_failure.argtypes = [ctypes.c_void_p, ctypes.c_int]
lib.aclmdlRICaptureGetInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p)]
status, model = ctypes.c_int(-1), ctypes.c_void_p()
lib.arm_capture_query_failure(0x1000, 5)
for _ in range(4):
    assert lib.aclmdlRICaptureGetInfo(0x1000, ctypes.byref(status), ctypes.byref(model)) == 0
assert lib.aclmdlRICaptureGetInfo(0x2000, ctypes.byref(status), ctypes.byref(model)) == 0
assert lib.capture_query_failure_hits() == 0
assert lib.aclmdlRICaptureGetInfo(0x1000, ctypes.byref(status), ctypes.byref(model)) == -4321
assert lib.aclmdlRICaptureGetInfo(0x1000, ctypes.byref(status), ctypes.byref(model)) == 0
assert status.value == 0 and model.value is None
assert lib.capture_query_failure_hits() == 1
"""
    _run_fault_shim_probe(code, kernel_close_faults, fake_rts)


@pytest.fixture(scope="module")
def prepare_release_faults(tmp_path_factory):
    if (prepared := os.environ.get("SIMPLER_UT_FIXTURE_DIR")) is not None:
        library = Path(prepared) / "prepare_release_faults.so"
        if not library.is_file():
            raise FileNotFoundError(library)
        return library
    return _build_prepare_release_faults(tmp_path_factory.mktemp("prepare-release-faults") / "faults.so")


def _build_prepare_release_faults(output):
    subprocess.run(
        [
            "c++",
            "-shared",
            "-fPIC",
            str((Path(__file__).resolve().parents[1] / "support") / "prepare_release_faults.cpp"),
            "-o",
            str(output),
        ],
        check=True,
    )
    return output


@pytest.mark.parametrize("actual_rc", [0, -4320])
def test_prepare_fault_shim_calls_the_original_before_injecting(prepare_release_faults, actual_rc):
    faults = ctypes.CDLL(str(prepare_release_faults))
    callback_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    calls = []

    @callback_type
    def original(runtime, api):
        calls.append((runtime, api))
        return actual_rc

    for operation, setter, counter, result in (
        ("publish_run_image_impl", "set_publication_result", "publication_call_count", "actual_publication_rc"),
        (
            "release_run_bindings_impl",
            "set_binding_release_result",
            "binding_release_call_count",
            "actual_binding_release_rc",
        ),
    ):
        configure = getattr(faults, setter)
        configure.argtypes = [ctypes.c_void_p, ctypes.c_int]
        configure(ctypes.cast(original, ctypes.c_void_p), -4324)
        invoke = getattr(faults, operation)
        invoke.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        assert invoke(0x1234, 0x5678) == (actual_rc or -4324)
        assert getattr(faults, counter)() == 1
        assert getattr(faults, result)() == actual_rc
    assert calls == [(0x1234, 0x5678), (0x1234, 0x5678)]


@pytest.mark.parametrize(("arch", "runtime"), _ONBOARD_CASES)
@pytest.mark.parametrize(
    "scenario",
    [
        "repeat_init",
        "init_failure",
        "stream_close",
        "event_close",
        "owned_free_close",
        "destroy_unclosed",
        "prepare",
        "fatal_device",
    ],
)
def test_kernel_lifecycle_retry(arch, runtime, scenario, kernel_close_faults, request):
    _binaries(arch, runtime)
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    env = dict(os.environ)
    env["LD_PRELOAD"] = str(kernel_close_faults) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    result = subprocess.run(
        [sys.executable, "-m", _PROBE_MODULE, arch, runtime, device, scenario],
        cwd=_PROJECT_ROOT,
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if scenario == "destroy_unclosed":
        assert "refusing to destroy an unclosed kernel context" in result.stdout + result.stderr
    if scenario == "fatal_device":
        # The quarantine is observable and terminal: both closes report that
        # the resources stay pinned, and destruction is refused because they
        # are still owned.
        combined = result.stdout + result.stderr
        assert combined.count("quarantined — resources stay pinned for the process lifetime") == 2
        assert "refusing to destroy an unclosed kernel context" in combined


_OUTPUT_PREFIX_BYTES = 1024


class RuntimeEnv(ctypes.Structure):
    """Ring capacities and the CMO request copied at Worker initialization."""

    _fields_ = [
        ("ring_task_window", ctypes.c_uint64 * 4),
        ("ring_heap", ctypes.c_uint64 * 4),
        ("ring_dep_pool", ctypes.c_uint64 * 4),
        ("sdma_cmo", ctypes.c_uint64),
    ]


class CallConfig(ctypes.Structure):
    """Mirror of the packed CallConfig the C ABI takes by pointer."""

    _pack_ = 1
    _fields_ = [
        ("enable_chip_swimlane", ctypes.c_int32),
        ("enable_core_swimlane", ctypes.c_int32),
        ("enable_dump_args", ctypes.c_int32),
        ("enable_pmu", ctypes.c_int32),
        ("enable_dep_gen", ctypes.c_int32),
        ("enable_scope_stats", ctypes.c_int32),
        ("core_swimlane_ring_size_mib", ctypes.c_int32),
        ("calendar_pgo_mode", ctypes.c_int32),
        ("has_outer_calendar_hash", ctypes.c_int32),
        ("outer_calendar_hash_reserved_", ctypes.c_int32),
        ("outer_calendar_hash", ctypes.c_uint64),
        ("output_prefix", ctypes.c_char * _OUTPUT_PREFIX_BYTES),
    ]


def _host_runtime_path(arch: str, variant: str, runtime: str) -> Path:
    path = _PROJECT_ROOT / "build" / "lib" / arch / variant / runtime / "libhost_runtime.so"
    if not path.exists():
        pytest.skip(f"{path} not built")
    return path


def _load(arch: str, variant: str, runtime: str) -> ctypes.CDLL:
    path = _host_runtime_path(arch, variant, runtime)
    if variant == "sim":
        # A simulated host runtime resolves its device entries against the
        # simulator context, which the worker normally loads for it.
        sim_context = _PROJECT_ROOT / "build" / "lib" / "libcpu_sim_context.so"
        if not sim_context.exists():
            pytest.skip(f"{sim_context} not built")
        ctypes.CDLL(str(sim_context), mode=ctypes.RTLD_GLOBAL)  # its hooks resolve by dlsym(RTLD_DEFAULT)
    # RTLD_LOCAL, as the worker loads it: two runtimes export the same entry
    # names, so a globally-scoped load makes the second one's calls land in
    # the first.
    lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
    lib.create_device_context.restype = ctypes.c_void_p
    lib.create_device_context.argtypes = []
    lib.destroy_device_context.argtypes = [ctypes.c_void_p]
    lib.finalize_device.argtypes = [ctypes.c_void_p]
    lib.finalize_device.restype = ctypes.c_int
    lib.committed_device_memory_ctx.argtypes = [ctypes.c_void_p]
    lib.committed_device_memory_ctx.restype = ctypes.c_size_t
    lib.simpler_kernel_mode_init.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_size_t,
        ctypes.c_char_p, ctypes.c_size_t,
        ctypes.c_char_p, ctypes.c_size_t,
        ctypes.POINTER(RuntimeEnv), ctypes.c_uint64,
    ]  # fmt: skip
    lib.simpler_kernel_mode_init.restype = ctypes.c_int
    lib.simpler_kernel_mode_prepare_callable.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.simpler_kernel_mode_prepare_callable.restype = ctypes.c_int
    lib.simpler_register_callable_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.simpler_register_callable_v2.restype = ctypes.c_int
    lib.simpler_init.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_size_t,
        ctypes.c_char_p, ctypes.c_size_t,
        ctypes.c_char_p, ctypes.c_size_t,
        ctypes.POINTER(RuntimeEnv), ctypes.c_void_p, ctypes.c_uint64,
    ]  # fmt: skip
    lib.simpler_init.restype = ctypes.c_int
    return lib


def _minimal_callable_image() -> bytes:
    """A structurally valid ChipCallable image — the smallest input that gets
    past argument validation and reaches the ordering verdict."""
    import ctypes as _ctypes  # noqa: PLC0415

    from simpler.task_interface import ArgDirection, ChipCallable  # noqa: PLC0415

    chip = ChipCallable.build(signature=[ArgDirection.IN], func_name="f", binary=b"\x00", children=[])
    return _ctypes.string_at(int(chip.buffer_ptr()), int(chip.buffer_size()))


def _onboard_binary_paths(arch: str, runtime: str) -> tuple[Path, Path, Path]:
    base = _PROJECT_ROOT / "build" / "lib" / arch / "onboard" / runtime
    dispatcher = _PROJECT_ROOT / "build" / "lib" / arch / "dispatcher" / "libsimpler_aicpu_dispatcher.so"
    files = (base / "libaicpu_kernel.so", base / "aicore_kernel.o", dispatcher)
    for path in files:
        if not path.exists():
            pytest.skip(f"{path} not built")
    return files


def _binaries(arch: str, runtime: str) -> tuple[bytes, bytes, bytes]:
    return tuple(path.read_bytes() for path in _onboard_binary_paths(arch, runtime))  # type: ignore[return-value]


@pytest.mark.parametrize(
    ("request_cmo", "window", "expected"),
    [
        (2, 0, PTO_RUNTIME_ERR_INVALID_ARGUMENT),
        (1, 3, PTO_RUNTIME_ERR_INVALID_ARGUMENT),
        (1, 1 << 30, PTO_RUNTIME_ERR_INVALID_ARGUMENT),
        (1, 0, PTO_RUNTIME_ERR_UNSUPPORTED),
    ],
)
def test_wse_validates_capacities_before_rejecting_cmo(request_cmo, window, expected):
    lib = _load("wse", "sim", "host_build_graph")
    env = RuntimeEnv(sdma_cmo=request_cmo)
    env.ring_task_window[0] = window
    ctx = lib.create_device_context()
    assert ctx
    try:
        args = (ctx, 0, None, 0, None, 0, None, 0, ctypes.byref(env))
        assert lib.simpler_init(*args, None, 0) == expected
        assert lib.simpler_kernel_mode_init(*args, 1) == expected
    finally:
        lib.destroy_device_context(ctx)


@pytest.mark.parametrize(("arch", "runtime"), _SIM_CASES)
def test_kernel_init_rejects_malformed_arguments(arch: str, runtime: str):
    """Every component runs the same structural validation before its verdict.

    The checks live in one shared header precisely so a stub and a real
    implementation accept and reject the same arguments; that parity is only
    provable against the loaded component.
    """
    lib = _load(arch, "sim", runtime)
    env = RuntimeEnv()
    payload = b"\x00\x01\x02\x03"
    ctx = lib.create_device_context()
    assert ctx
    try:
        # A binary and its size describe one object, so a pointer without a
        # size — or a size without a pointer — is structurally invalid.
        assert (
            lib.simpler_kernel_mode_init(
                ctx, 0, None, len(payload), payload, len(payload), payload, len(payload), ctypes.byref(env), 1
            )
            == PTO_RUNTIME_ERR_INVALID_ARGUMENT
        )
        # A negative device and a zero generation are both out of contract.
        for device_id, generation in ((-1, 1), (0, 0)):
            assert (
                lib.simpler_kernel_mode_init(
                    ctx,
                    device_id,
                    payload,
                    len(payload),
                    payload,
                    len(payload),
                    payload,
                    len(payload),
                    ctypes.byref(env),
                    generation,
                )  # fmt: skip
                == PTO_RUNTIME_ERR_INVALID_ARGUMENT
            )
        # A null RuntimeEnv is rejected before anything else is read.
        assert (
            lib.simpler_kernel_mode_init(
                ctx, 0, payload, len(payload), payload, len(payload), payload, len(payload), None, 1
            )
            == PTO_RUNTIME_ERR_INVALID_ARGUMENT
        )
    finally:
        lib.destroy_device_context(ctx)


def _run_lifecycle_retry(arch, runtime, device, scenario):
    lib = _load(arch, "onboard", runtime)
    # Caller-owned binding precedes kernel init and the forbidden-call window.
    lib.rtSetDevice.argtypes = [ctypes.c_int]
    lib.rtSetDevice.restype = ctypes.c_int
    assert lib.rtSetDevice(device) == 0
    aicpu, aicore, dispatcher = _binaries(arch, runtime)
    env = RuntimeEnv()
    ctx = lib.create_device_context()
    init_args = (
        ctx,
        device,
        aicpu,
        len(aicpu),
        aicore,
        len(aicore),
        dispatcher,
        len(dispatcher),
        ctypes.byref(env),
        1,
    )
    faults = ctypes.CDLL(None)
    faults.bind_test_log.argtypes = [ctypes.c_void_p]
    faults.bind_test_log.restype = ctypes.c_int
    assert faults.bind_test_log(lib._handle) == 0
    faults.arm_destroy_failure.argtypes = [ctypes.c_int]
    faults.arm_destroy_failure_after.argtypes = [ctypes.c_int, ctypes.c_int]
    faults.destroy_attempts.restype = ctypes.c_int
    lib.ensure_acl_ready_ctx.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ensure_acl_ready_ctx.restype = ctypes.c_int
    faults.acl_call_count.argtypes = [ctypes.c_int]
    faults.acl_call_count.restype = ctypes.c_int
    faults.arm_acl_guard()
    # Prove each interceptor counts and refuses calls before trusting zeros.
    forbidden_args = (
        ("aclInit", ctypes.c_char_p, None),
        ("aclrtSetDevice", ctypes.c_int, device),
        ("aclrtResetDevice", ctypes.c_int, device),
        ("aclrtResetDeviceForce", ctypes.c_int, device),
        ("aclFinalize", None, None),
        ("rtDeviceReset", ctypes.c_int, device),
    )
    for i, (symbol, argtype, value) in enumerate(forbidden_args):
        fn = getattr(faults, symbol)
        fn.argtypes = [] if argtype is None else [argtype]
        fn.restype = ctypes.c_int
        assert (fn() if argtype is None else fn(value)) == -4322
        assert faults.acl_call_count(i) == 1
    faults.arm_acl_guard()
    if scenario == "init_failure":
        faults.arm_destroy_failure(3)
    assert lib.simpler_kernel_mode_init(*init_args) == (-4321 if scenario == "init_failure" else 0)
    finalized = False
    try:
        # These exported C++ methods use the Linux Itanium ABI. Resolve the
        # actual runtime's methods rather than adding production test hooks.
        force_reset = getattr(lib, "_ZN12DeviceRunner18force_reset_deviceEv")
        force_reset.argtypes = [ctypes.c_void_p]
        force_reset.restype = ctypes.c_int
        assert force_reset(ctx) == PTO_RUNTIME_ERR_INVALID_STATE
        assert lib.ensure_acl_ready_ctx(ctx, device) == PTO_RUNTIME_ERR_INVALID_STATE
        if scenario == "fatal_device":
            recover = getattr(lib, "_ZN12DeviceRunner31recover_device_or_mark_unusableEi")
            recover.argtypes = [ctypes.c_void_p, ctypes.c_int]
            recover.restype = None
            accepts = getattr(lib, "_ZNK12DeviceRunner14can_accept_runEv")
            accepts.argtypes = [ctypes.c_void_p]
            accepts.restype = ctypes.c_bool
            assert accepts(ctx)
            # Arm the interceptor to prove the absence: a borrowed context
            # recovers by poisoning itself, so it drains no device it does not
            # own. The real recovery method sets device_unusable_ and real
            # finalize must then take the fatal-device branch.
            faults.arm_fatal_drain()
            recover(ctx, 507018)
            assert faults.fatal_drain_count() == 0
            assert not accepts(ctx)
            assert force_reset(ctx) == PTO_RUNTIME_ERR_INVALID_STATE
            # A borrowed device gets no reset, and no reset means no confirmed
            # recovery: finalize quarantines and says so rather than reporting
            # a clean teardown it did not perform. The streams, events and
            # argument blocks are still live on the caller's device, so they
            # stay owned — which is why destruction is still refused, and why a
            # repeat finalize reaches them again instead of returning early on
            # a cleared device identity.
            assert lib.finalize_device(ctx) == PTO_RUNTIME_ERR_INVALID_STATE
            assert lib.finalize_device(ctx) == PTO_RUNTIME_ERR_INVALID_STATE
            assert faults.fatal_drain_count() == 0
            assert not accepts(ctx)
            finalized = True
        elif scenario == "destroy_unclosed":
            lib.destroy_device_context(ctx)
            assert lib.ensure_acl_ready_ctx(ctx, device) == PTO_RUNTIME_ERR_INVALID_STATE
            assert lib.finalize_device(ctx) == 0
            finalized = True
        elif scenario == "prepare":
            _check_prepare_reuse(lib, ctx, arch, runtime)
            finalized = True
        elif scenario == "owned_free_close":
            _check_prepare_reuse(lib, ctx, arch, runtime, close=False)
            # Inject a device-free failure, then follow that exact address.
            # Other resources can remain to be released after the first close
            # stops; their frees must not be confused with this owner's retry.
            faults.arm_destroy_failure_after(4, 1)
            assert lib.finalize_device(ctx) != 0
            assert faults.failed_destroy_retry_attempts() == 1
            assert faults.failed_destroy_retry_successes() == 0
            assert lib.committed_device_memory_ctx(ctx) > 0
            assert lib.finalize_device(ctx) == 0
            assert faults.failed_destroy_retry_attempts() == 2, faults.failed_destroy_retry_attempts()
            assert faults.failed_destroy_retry_successes() == 1
            assert lib.committed_device_memory_ctx(ctx) == 0
            assert lib.finalize_device(ctx) == 0
            assert faults.failed_destroy_retry_attempts() == 2, faults.failed_destroy_retry_attempts()
            finalized = True
        elif scenario in ("repeat_init", "init_failure"):
            assert lib.simpler_kernel_mode_init(*init_args) == PTO_RUNTIME_ERR_INVALID_STATE
            assert lib.ensure_acl_ready_ctx(ctx, device) == PTO_RUNTIME_ERR_INVALID_STATE
            assert lib.finalize_device(ctx) == 0
            finalized = True
        else:
            _check_stream_or_event_close_retry(lib, ctx, faults, scenario)
            finalized = True
    finally:
        if not finalized:
            assert lib.finalize_device(ctx) == 0
        lib.destroy_device_context(ctx)
        names = (
            "aclInit",
            "aclrtSetDevice",
            "aclrtResetDevice",
            "aclrtResetDeviceForce",
            "aclFinalize",
            "rtDeviceReset",
        )
        assert {name: faults.acl_call_count(i) for i, name in enumerate(names)} == dict.fromkeys(names, 0)
        # The runtime has finished without resetting its borrowed device. The
        # test caller now releases the primary context it created above.
        faults.disarm_acl_guard()
        if scenario != "fatal_device":
            _reset_caller_device(lib, device)


def _check_stream_or_event_close_retry(lib, ctx, faults, scenario):
    if scenario == "stream_close":
        faults.arm_destroy_failure(1)
        assert lib.finalize_device(ctx) == -4321
        first_attempts = faults.destroy_attempts()
        assert first_attempts > 0
        assert lib.finalize_device(ctx) == 0
        assert faults.destroy_attempts() == first_attempts + 1
        return

    # Other event owners may still have work on retry. Track only
    # the completion event whose first destroy was refused.
    faults.arm_destroy_failure(2)
    assert lib.finalize_device(ctx) == -4321
    assert faults.failed_destroy_retry_attempts() == 1
    assert faults.failed_destroy_retry_successes() == 0
    assert lib.finalize_device(ctx) == 0
    assert faults.failed_destroy_retry_attempts() == 2, faults.failed_destroy_retry_attempts()
    assert faults.failed_destroy_retry_successes() == 1
    assert lib.finalize_device(ctx) == 0
    assert faults.failed_destroy_retry_attempts() == 2, faults.failed_destroy_retry_attempts()
    assert faults.failed_destroy_retry_successes() == 1


def _require_assertions_enabled() -> None:
    if not __debug__:
        raise SystemExit(
            "Hardware probe subprocesses require Python assertions (__debug__=True); run without PYTHONOPTIMIZE or -O."
        )


def _reset_caller_device(lib, device):
    lib.rtDeviceReset.argtypes = [ctypes.c_int]
    lib.rtDeviceReset.restype = ctypes.c_int
    rc = lib.rtDeviceReset(device)
    assert rc == 0, f"caller rtDeviceReset({device}) failed with {rc}"


def _compile_prepare_orchestration(arch, runtime):
    import tempfile  # noqa: PLC0415

    from simpler_setup.kernel_compiler import KernelCompiler  # noqa: PLC0415

    with tempfile.TemporaryDirectory(prefix="kernel-prepare-") as build_dir:
        return KernelCompiler(arch).compile_orchestration(
            runtime, str(Path(__file__).resolve().parents[1] / "kernel_prepare_orchestration.cpp"), build_dir=build_dir
        )


def _prepared_callable_image(arch, runtime, *, signature=(), function="kernel_prepare_orchestration") -> bytes:
    """A real orchestration callable image — both registration paths validate
    and hash the whole image, and the AICPU prewarm loads its SO."""
    from simpler.task_interface import ChipCallable  # noqa: PLC0415

    if (prepared := os.environ.get("SIMPLER_UT_FIXTURE_DIR")) is not None:
        binary = (Path(prepared) / arch / runtime / "prepare.so").read_bytes()
    else:
        binary = _compile_prepare_orchestration(arch, runtime)
    chip = ChipCallable.build(signature=list(signature), func_name=function, binary=binary, children=[])
    return ctypes.string_at(int(chip.buffer_ptr()), int(chip.buffer_size()))


def _check_prepare_reuse(lib, ctx, arch, runtime, *, close=True):
    image = _prepared_callable_image(arch, runtime)
    before = lib.committed_device_memory_ctx(ctx)
    assert lib.simpler_kernel_mode_prepare_callable(ctx, 0, image, len(image)) == 0
    prepared = lib.committed_device_memory_ctx(ctx)
    assert prepared > before
    # Duplicate registration is rejected; it must not disturb the first ID.
    assert lib.simpler_kernel_mode_prepare_callable(ctx, 0, image, len(image)) != 0
    assert lib.committed_device_memory_ctx(ctx) == prepared
    # Identical bytes deduplicate the callable upload. The second ID also
    # reuses the context's persistent argument blocks, so neither adds GM.
    auto_id = ctypes.c_int32(-1)
    assert lib.simpler_register_callable_v2(ctx, image, len(image), ctypes.byref(auto_id)) == 0
    assert auto_id.value == 1
    assert lib.committed_device_memory_ctx(ctx) == prepared
    if close:
        assert lib.finalize_device(ctx) == 0
        assert lib.committed_device_memory_ctx(ctx) == 0
        assert lib.simpler_kernel_mode_prepare_callable(ctx, 2, image, len(image)) == PTO_RUNTIME_ERR_INVALID_STATE


@pytest.mark.parametrize(("arch", "runtime"), _SIM_CASES)
def test_kernel_prepare_rejects_a_context_with_no_kernel_claim(arch: str, runtime: str):
    """Structurally valid calls on a context that never claimed kernel mode
    are an ordering error, not an argument error."""
    lib = _load(arch, "sim", runtime)
    image = _minimal_callable_image()
    ctx = lib.create_device_context()
    assert ctx
    try:
        assert lib.simpler_kernel_mode_prepare_callable(ctx, 0, image, len(image)) == PTO_RUNTIME_ERR_INVALID_STATE
        # An out-of-range callable id and a truncated image are argument
        # errors, so the structural checks run before the ordering one.
        assert lib.simpler_kernel_mode_prepare_callable(ctx, -1, image, len(image)) == PTO_RUNTIME_ERR_INVALID_ARGUMENT
        assert lib.simpler_kernel_mode_prepare_callable(ctx, 0, image, 1) == PTO_RUNTIME_ERR_INVALID_ARGUMENT
    finally:
        lib.destroy_device_context(ctx)


@pytest.mark.parametrize(("arch", "runtime"), _SIM_CASES)
def test_simulated_components_report_kernel_mode_unsupported(arch: str, runtime: str):
    """A component without kernel-mode execution still validates first, then
    reports unsupported — it never claims a mode it cannot honor."""
    lib = _load(arch, "sim", runtime)
    env = RuntimeEnv()
    payload = b"\x00"
    ctx = lib.create_device_context()
    assert ctx
    try:
        assert (
            lib.simpler_kernel_mode_init(
                ctx, 0, payload, len(payload), payload, len(payload), payload, len(payload), ctypes.byref(env), 1
            )
            == PTO_RUNTIME_ERR_UNSUPPORTED
        )
        # The refused init took no claim, so the context is still free.
        image = _minimal_callable_image()
        assert lib.simpler_kernel_mode_prepare_callable(ctx, 0, image, len(image)) == PTO_RUNTIME_ERR_INVALID_STATE
    finally:
        lib.destroy_device_context(ctx)


@pytest.mark.parametrize(("arch", "runtime"), _SIM_CASES)
def test_simulated_caller_owned_runs_are_unsupported(arch: str, runtime: str):
    lib = _load(arch, "sim", runtime)
    _native_run_storage(lib)
    lib.simpler_submit_run_on_stream.argtypes = [ctypes.c_void_p] * 3
    assert lib.simpler_prepare_caller_run(None, None, 0, None, None, None) == PTO_RUNTIME_ERR_UNSUPPORTED
    assert lib.simpler_submit_run_on_stream(None, None, None) == PTO_RUNTIME_ERR_UNSUPPORTED


@contextmanager
def _preserve_callers_sim_device(*, unclaimed_device=None):
    sim = ctypes.CDLL(str(_PROJECT_ROOT / "build/lib/libcpu_sim_context.so"))
    for name in ("pto_cpu_sim_bind_device", "pto_cpu_sim_acquire_device", "pto_cpu_sim_release_device"):
        getattr(sim, name).argtypes = [ctypes.c_int]
    sim.pto_sim_get_pipe_shared_state.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    sim.pto_sim_get_pipe_shared_state.restype = ctypes.c_void_p
    previous = sim.pto_cpu_sim_get_bound_device()
    device = 17
    sim.pto_cpu_sim_acquire_device(device)
    sim.pto_cpu_sim_bind_device(device)
    try:
        storage = sim.pto_sim_get_pipe_shared_state(42, 64)
        assert storage
        ctypes.c_uint64.from_address(storage).value = 1234
        yield
        assert sim.pto_cpu_sim_get_bound_device() == device
        # Check existence/address before reading: the rejected path must not free it.
        assert sim.pto_sim_get_pipe_shared_state(42, 64) == storage
        assert ctypes.c_uint64.from_address(storage).value == 1234
        if unclaimed_device is not None:
            # Binding alone does not create a device's shared pipe storage.
            sim.pto_cpu_sim_bind_device(unclaimed_device)
            assert sim.pto_sim_get_pipe_shared_state(42, 64) is None
    finally:
        sim.pto_cpu_sim_release_device(device)
        sim.pto_cpu_sim_bind_device(previous)


@pytest.mark.parametrize(("arch", "runtime"), _SIM_CASES)
def test_unclaimed_sim_close_preserves_the_callers_device(arch, runtime):
    lib = _load(arch, "sim", runtime)
    with _preserve_callers_sim_device():
        ctx = lib.create_device_context()
        assert ctx
        try:
            assert lib.finalize_device(ctx) == 0
        finally:
            lib.destroy_device_context(ctx)


@pytest.mark.parametrize("runtime", _RUNTIMES)
def test_rejected_cmo_init_preserves_the_callers_sim_device(runtime):
    lib = _load("a2a3", "sim", runtime)
    env = RuntimeEnv(sdma_cmo=1)
    requested = 18
    with _preserve_callers_sim_device(unclaimed_device=requested):
        ctx = lib.create_device_context()
        assert ctx
        try:
            rc = lib.simpler_init(ctx, requested, None, 0, None, 0, None, 0, ctypes.byref(env), None, 0)
            assert rc == PTO_RUNTIME_ERR_UNSUPPORTED
        finally:
            lib.destroy_device_context(ctx)


def _run_borrowed_bringup(arch: str, runtime: str, device_id: int):
    lib = _load(arch, "onboard", runtime)
    aicpu, aicore, dispatcher = _binaries(arch, runtime)
    env = RuntimeEnv()
    lib.rtSetDevice.argtypes = [ctypes.c_int]
    lib.rtSetDevice.restype = ctypes.c_int
    rc = lib.rtSetDevice(device_id)
    assert rc == 0, f"rtSetDevice({device_id}) failed with {rc}"

    ctx = None
    closed = False
    try:
        ctx = lib.create_device_context()
        assert ctx
        assert (
            lib.simpler_kernel_mode_init(
                ctx,
                device_id,
                aicpu,
                len(aicpu),
                aicore,
                len(aicore),
                dispatcher,
                len(dispatcher),
                ctypes.byref(env),
                1,
            )  # fmt: skip
            == 0
        )
        if arch == "a2a3":
            # Readiness belongs to the hidden Kernel streams, not the unused
            # Program stream pool. Closing the context must revoke it.
            lib.supports_joined_native_launch_ctx.argtypes = [ctypes.c_void_p]
            lib.supports_joined_native_launch_ctx.restype = ctypes.c_int
            assert lib.supports_joined_native_launch_ctx(ctx) == 1
        # The claim is exclusive for the context's whole life.
        assert (
            lib.simpler_init(
                ctx,
                device_id,
                aicpu,
                len(aicpu),
                aicore,
                len(aicore),
                dispatcher,
                len(dispatcher),
                ctypes.byref(env),
                None,
                0,
            )  # fmt: skip
            == PTO_RUNTIME_ERR_INVALID_STATE
        )
        assert lib.finalize_device(ctx) == 0
        closed = True
        if arch == "a2a3":
            assert lib.supports_joined_native_launch_ctx(ctx) == 0
    finally:
        # Destroying after a clean close is allowed; an unclosed kernel
        # context would be refused and leaked instead.
        if not ctx:
            _reset_caller_device(lib, device_id)
        else:
            if not closed:
                closed = lib.finalize_device(ctx) == 0
            lib.destroy_device_context(ctx)
            if closed:
                _reset_caller_device(lib, device_id)


def _run_acl_only_caller_memory(runtime, device):
    lib = _load("a5", "onboard", runtime)
    lib.ensure_acl_ready_ctx.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.device_malloc_ctx.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.device_malloc_ctx.restype = ctypes.c_void_p
    lib.device_free_caller_buffer_ctx.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    ctx = lib.create_device_context()
    assert ctx
    try:
        assert lib.ensure_acl_ready_ctx(ctx, device) == 0
        before = lib.committed_device_memory_ctx(ctx)
        ptr = lib.device_malloc_ctx(ctx, 512)
        assert ptr
        assert lib.committed_device_memory_ctx(ctx) == before + 512
        assert lib.device_free_caller_buffer_ctx(ctx, ptr) == 0
        assert lib.committed_device_memory_ctx(ctx) == before
    finally:
        assert lib.finalize_device(ctx) == 0
        lib.destroy_device_context(ctx)


@pytest.mark.requires_hardware
@pytest.mark.platforms(["a5"])
@pytest.mark.parametrize("runtime", _RUNTIMES)
def test_acl_only_caller_memory(runtime, request):
    _host_runtime_path("a5", "onboard", runtime)
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    subprocess.run(
        [sys.executable, "-m", _PROBE_MODULE, "a5", runtime, device, "acl_only_caller_memory"],
        cwd=_PROJECT_ROOT,
        check=True,
        timeout=180,
    )


@pytest.mark.parametrize(("arch", "runtime"), _ONBOARD_CASES)
def test_kernel_context_brings_up_and_closes_on_a_borrowed_device(arch: str, runtime: str, request):
    """Bring up and close a borrowed kernel context with an exclusive mode claim."""
    _host_runtime_path(arch, "onboard", runtime)
    _onboard_binary_paths(arch, runtime)
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    # The caller's RTS primary context lives until the child exits. Keeping it
    # out of the xdist worker lets later tests reuse that worker's device.
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            _PROBE_MODULE,
            arch,
            runtime,
            device,
            "borrowed_bringup",
        ],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(("arch", "runtime"), _SIM_CASES)
def test_auto_registration_rejects_uninitialized_context(arch, runtime):
    lib = _load(arch, "sim", runtime)
    image = _minimal_callable_image()
    ctx = lib.create_device_context()
    assert ctx
    try:
        out = ctypes.c_int32(99)
        assert lib.simpler_register_callable_v2(ctx, image, len(image), None) == PTO_RUNTIME_ERR_INVALID_ARGUMENT
        assert lib.simpler_register_callable_v2(ctx, image, 1, ctypes.byref(out)) == PTO_RUNTIME_ERR_INVALID_ARGUMENT
        assert out.value == -1
        out.value = 99
        assert (
            lib.simpler_register_callable_v2(ctx, image, len(image), ctypes.byref(out)) == PTO_RUNTIME_ERR_INVALID_STATE
        )
        assert out.value == -1
    finally:
        lib.destroy_device_context(ctx)


@pytest.mark.parametrize("arch", _ARCHES)
def test_auto_registration_rejects_failed_program_init(arch):
    runtime = "tensormap_and_ringbuffer"
    lib = _load(arch, "sim", runtime)
    image = _minimal_callable_image()
    ctx = lib.create_device_context()
    assert ctx
    try:
        # A non-power-of-two task window cannot initialize a context.
        env = RuntimeEnv()
        env.ring_task_window[0] = 3
        assert (
            lib.simpler_init(ctx, 0, None, 0, None, 0, None, 0, ctypes.byref(env), None, 0)
            == PTO_RUNTIME_ERR_INVALID_ARGUMENT
        )
        committed = lib.committed_device_memory_ctx(ctx)
        for _ in range(2):
            out = ctypes.c_int32(99)
            assert (
                lib.simpler_register_callable_v2(ctx, image, len(image), ctypes.byref(out))
                == PTO_RUNTIME_ERR_INVALID_STATE
            )
            assert out.value == -1
            assert lib.committed_device_memory_ctx(ctx) == committed
        assert lib.finalize_device(ctx) == 0
        base = _PROJECT_ROOT / "build" / "lib" / arch / "sim" / runtime
        aicpu = (base / "libaicpu_kernel.so").read_bytes()
        aicore = (base / "libaicore_kernel.so").read_bytes()
        init_args = (ctx, 0, aicpu, len(aicpu), aicore, len(aicore), None, 0, None, None, 0)
        image = _prepared_callable_image(arch + "sim", runtime)
        for _ in range(2):
            assert lib.simpler_init(*init_args) == 0
            out = ctypes.c_int32(99)
            assert lib.simpler_register_callable_v2(ctx, image, len(image), ctypes.byref(out)) == 0
            assert out.value == 0
            assert lib.finalize_device(ctx) == 0
            out.value = 99
            assert (
                lib.simpler_register_callable_v2(ctx, image, len(image), ctypes.byref(out))
                == PTO_RUNTIME_ERR_INVALID_STATE
            )
            assert out.value == -1
    finally:
        assert lib.finalize_device(ctx) == 0
        lib.destroy_device_context(ctx)


def _run_program_auto_register(arch, runtime):
    from _task_interface import _ChipWorker  # noqa: PLC0415
    from simpler.task_interface import ChipCallable  # noqa: PLC0415

    base = _PROJECT_ROOT / "build" / "lib" / arch / "sim" / runtime
    image = _prepared_callable_image(arch + "sim", runtime)
    callable_image = ChipCallable.from_bytes(image)
    worker = _ChipWorker()
    with pytest.raises(RuntimeError, match="not initialized"):
        worker.register_callable(callable_image)
    worker.init(
        str(base / "libhost_runtime.so"),
        str(base / "libaicpu_kernel.so"),
        str(base / "libaicore_kernel.so"),
        "",
        0,
        sim_context_path=str(_PROJECT_ROOT / "build" / "lib" / "libcpu_sim_context.so"),
    )
    try:
        worker.register_callable(0, callable_image)
        with pytest.raises(RuntimeError, match="code -1004"):
            worker.register_callable(0, callable_image)
        for expected in range(1, 64):
            assert worker.register_callable(callable_image) == expected
        with pytest.raises(RuntimeError, match="registration failed"):
            worker.register_callable(callable_image)
        worker.unregister_callable(1)
        assert worker.register_callable(callable_image) == 1
    finally:
        worker.finalize()
    with pytest.raises(RuntimeError, match="not initialized"):
        worker.register_callable(callable_image)


def _run_program_auto_register_threads(arch, runtime):
    import threading  # noqa: PLC0415

    from _task_interface import _ChipWorker  # noqa: PLC0415
    from simpler.task_interface import ChipCallable  # noqa: PLC0415

    base = _PROJECT_ROOT / "build" / "lib" / arch / "sim" / runtime
    image = _prepared_callable_image(arch + "sim", runtime)
    callable_image = ChipCallable.from_bytes(image)
    worker = _ChipWorker()
    worker.init(
        str(base / "libhost_runtime.so"),
        str(base / "libaicpu_kernel.so"),
        str(base / "libaicore_kernel.so"),
        "",
        0,
        sim_context_path=str(_PROJECT_ROOT / "build" / "lib" / "libcpu_sim_context.so"),
    )
    try:
        ids = []
        failures = []
        guard = threading.Lock()

        def register():
            try:
                callable_id = worker.register_callable(callable_image)
            except BaseException as exc:  # noqa: BLE001
                with guard:
                    failures.append(exc)
                return
            with guard:
                ids.append(callable_id)

        threads = [threading.Thread(target=register) for _ in range(16)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not failures, failures
        assert sorted(ids) == list(range(len(threads)))
    finally:
        worker.finalize()


@pytest.mark.parametrize(("arch", "runtime"), _SIM_CASES)
def test_program_auto_registration_shares_legacy_ids(arch, runtime):
    _load(arch, "sim", runtime)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            _PROBE_MODULE,
            arch,
            runtime,
            "0",
            "program_auto_register",
        ],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(("arch", "runtime"), _SIM_CASES)
def test_program_auto_registration_is_thread_safe(arch, runtime):
    _load(arch, "sim", runtime)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            _PROBE_MODULE,
            arch,
            runtime,
            "0",
            "program_auto_register_threads",
        ],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _run_auto_prepare(arch, runtime, device):
    lib = _load(arch, "onboard", runtime)
    lib.rtSetDevice.argtypes = [ctypes.c_int]
    lib.rtSetDevice.restype = ctypes.c_int
    rc = lib.rtSetDevice(device)
    assert rc == 0, f"rtSetDevice({device}) failed with {rc}"
    contexts = _CallerContexts(lib, device)
    contexts.open_alternate()
    ctx = lib.create_device_context()
    assert ctx
    aicpu, aicore, dispatcher = _binaries(arch, runtime)
    env = RuntimeEnv()
    image = _prepared_callable_image(arch, runtime)
    out = ctypes.c_int32(999)
    entry = lib.simpler_register_callable_v2

    def prepare():
        out.value = 999
        return entry(ctx, image, len(image), ctypes.byref(out))

    try:
        assert prepare() == PTO_RUNTIME_ERR_INVALID_STATE
        assert out.value == -1
        assert (
            lib.simpler_kernel_mode_init(
                ctx,
                device,
                aicpu,
                len(aicpu),
                aicore,
                len(aicore),
                dispatcher,
                len(dispatcher),
                ctypes.byref(env),
                77,
            )
            == 0
        )
        assert entry(ctx, image, len(image), None) == PTO_RUNTIME_ERR_INVALID_ARGUMENT
        assert entry(ctx, image, 1, ctypes.byref(out)) == PTO_RUNTIME_ERR_INVALID_ARGUMENT
        assert out.value == -1
        with contexts.other():
            assert prepare() == PTO_RUNTIME_ERR_INVALID_STATE
            assert out.value == -1
        assert lib.simpler_kernel_mode_prepare_callable(ctx, 0, image, len(image)) == 0
        resident = lib.committed_device_memory_ctx(ctx)
        for expected in range(1, 64):
            assert prepare() == 0
            assert out.value == expected
            if runtime == "tensormap_and_ringbuffer":
                assert lib.committed_device_memory_ctx(ctx) == resident
        assert prepare() == PTO_RUNTIME_ERR_INVALID_STATE
        assert out.value == -1
        assert lib.simpler_unregister_callable(ctx, 1) == 0
        assert prepare() == 0
        assert out.value == 1
        assert lib.finalize_device(ctx) == 0
        assert prepare() == PTO_RUNTIME_ERR_INVALID_STATE
        assert out.value == -1
        assert lib.committed_device_memory_ctx(ctx) == 0
    finally:
        assert lib.finalize_device(ctx) == 0
        lib.destroy_device_context(ctx)
        contexts.close()
        # This subprocess created the primary context with rtSetDevice above.
        # Release it only after every borrowed-context assertion and cleanup.
        _reset_caller_device(lib, device)


@pytest.mark.parametrize(
    ("arch", "runtime"),
    [
        pytest.param(arch, runtime, marks=[pytest.mark.requires_hardware, pytest.mark.platforms([arch])])
        for arch in _ARCHES
        for runtime in _RUNTIMES
    ],
)
def test_versioned_registration_allocates_ids_without_replacing_legacy_entries(arch, runtime, request):
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            _PROBE_MODULE,
            arch,
            runtime,
            device,
            "auto_register",
        ],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _run_mode_isolation(arch, runtime, device, mode, *, before_init=None, finalize_fn=None, reset_fn=None):
    _require_assertions_enabled()
    lib = _load(arch, "onboard", runtime)
    lib.simpler_get_init_error_ctx.argtypes = [ctypes.c_void_p]
    lib.simpler_get_init_error_ctx.restype = ctypes.c_char_p
    aicpu, aicore, dispatcher = _binaries(arch, runtime)
    env = RuntimeEnv()
    device_acquired = False
    needs_finalize = False
    ctx = None
    close_device = finalize_fn or lib.finalize_device
    reset_device = reset_fn or _reset_caller_device
    try:
        if mode == "kernel":
            lib.rtSetDevice.argtypes = [ctypes.c_int]
            lib.rtSetDevice.restype = ctypes.c_int
            rc = lib.rtSetDevice(device)
            assert rc == 0, f"rtSetDevice({device}) failed with {rc}"
            device_acquired = True
        ctx = lib.create_device_context()
        assert ctx
        if before_init is not None:
            before_init(lib, ctx)
        common = (
            ctx,
            device,
            aicpu,
            len(aicpu),
            aicore,
            len(aicore),
            dispatcher,
            len(dispatcher),
            ctypes.byref(env),
        )

        def init_program():
            return lib.simpler_init(*common, None, 0)

        def init_kernel():
            return lib.simpler_kernel_mode_init(*common, 77)

        init, incompatible = (init_kernel, init_program) if mode == "kernel" else (init_program, init_kernel)
        needs_finalize = True
        rc = init()
        assert rc == 0, f"init({mode}, device={device}) failed with {rc}: {lib.simpler_get_init_error_ctx(ctx)!r}"
        committed = lib.committed_device_memory_ctx(ctx)
        assert incompatible() == PTO_RUNTIME_ERR_INVALID_STATE
        assert lib.committed_device_memory_ctx(ctx) == committed
        finalize_rc = close_device(ctx)
        if finalize_rc == 0:
            needs_finalize = False
        assert finalize_rc == 0
        # Finalization releases resources, but does not erase the handle's mode identity.
        assert incompatible() == PTO_RUNTIME_ERR_INVALID_STATE
        assert lib.committed_device_memory_ctx(ctx) == 0
        if mode == "program":
            needs_finalize = True
            reinit_rc = init_program()
            assert reinit_rc == 0, lib.simpler_get_init_error_ctx(ctx)
            finalize_rc = close_device(ctx)
            if finalize_rc == 0:
                needs_finalize = False
            assert finalize_rc == 0
    finally:
        body_exc = sys.exc_info()[1]
        cleanup_rc = 0
        if ctx is not None:
            if needs_finalize:
                cleanup_rc = close_device(ctx)
                if cleanup_rc == 0:
                    needs_finalize = False
                    lib.destroy_device_context(ctx)
            else:
                lib.destroy_device_context(ctx)
        if mode == "kernel" and device_acquired and not needs_finalize:
            reset_device(lib, device)
        if cleanup_rc != 0:
            if body_exc is not None:
                print(f"cleanup finalize_device failed with {cleanup_rc}", file=sys.stderr)
            else:
                raise AssertionError(f"finalize_device failed with {cleanup_rc}")


def _run_mode_isolation_init_rollback(arch, runtime, device, retry_outcome):
    _require_assertions_enabled()
    faults = ctypes.CDLL(None)
    faults.bind_test_log.argtypes = [ctypes.c_void_p]
    faults.bind_test_log.restype = ctypes.c_int
    faults.arm_func_lookup_failure.argtypes = [ctypes.c_int]
    faults.arm_unload_failures.argtypes = [ctypes.c_int]
    faults.unload_call_count.restype = ctypes.c_int
    faults.reset_call_count.restype = ctypes.c_int

    events = []
    orig_finalize = None

    def before_init(lib, _ctx):
        nonlocal orig_finalize
        orig_finalize = lib.finalize_device
        assert faults.bind_test_log(lib._handle) == 0
        faults.arm_func_lookup_failure(1)
        faults.arm_unload_failures(1 if retry_outcome == "retry_ok" else 2)

    def tracked_finalize(ctx):
        assert orig_finalize is not None
        rc = orig_finalize(ctx)
        events.append(("finalize", rc, faults.unload_call_count()))
        return rc

    def tracked_reset(lib, dev):
        events.append(("reset", faults.unload_call_count()))
        _reset_caller_device(lib, dev)

    caught = None
    try:
        _run_mode_isolation(
            arch,
            runtime,
            device,
            "kernel",
            before_init=before_init,
            finalize_fn=tracked_finalize,
            reset_fn=tracked_reset,
        )
    except AssertionError as exc:
        caught = exc
    assert caught is not None and "init(kernel," in str(caught), repr(caught)
    if retry_outcome == "retry_ok":
        assert events == [("finalize", 0, 2), ("reset", 2)], events
        assert faults.unload_call_count() == 2
        assert faults.reset_call_count() == 0, faults.reset_call_count()
    else:
        assert len(events) == 1 and events[0][0] == "finalize" and events[0][1] != 0 and events[0][2] == 2, events
        assert faults.unload_call_count() == 2
        assert faults.reset_call_count() == 0, faults.reset_call_count()


@pytest.mark.parametrize("mode", ["program", "kernel"])
@pytest.mark.parametrize(
    ("arch", "runtime"),
    [
        pytest.param(arch, runtime, marks=[pytest.mark.requires_hardware, pytest.mark.platforms([arch])])
        for arch in _ARCHES
        for runtime in _RUNTIMES
    ],
)
def test_mode_identity_survives_incompatible_init_and_close(arch, runtime, mode, request):
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    result = subprocess.run(
        [sys.executable, "-m", _PROBE_MODULE, arch, runtime, device, "mode_" + mode],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("retry_outcome", ["retry_ok", "retry_fail"])
@pytest.mark.parametrize(("arch", "runtime"), _ONBOARD_CASES)
def test_mode_isolation_partial_init_rollback_gates_reset(arch, runtime, retry_outcome, kernel_close_faults, request):
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    env = dict(os.environ)
    env["LD_PRELOAD"] = str(kernel_close_faults) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    result = subprocess.run(
        [sys.executable, "-m", _PROBE_MODULE, arch, runtime, device, "mode_init_rollback_" + retry_outcome],
        cwd=_PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if retry_outcome == "retry_fail":
        assert "cleanup finalize_device failed with " in result.stderr


@pytest.mark.parametrize(
    "probe",
    ["mode_isolation", "host_ddr", "stateful_calls"],
)
def test_hardware_probe_rejects_python_optimize(probe):
    env = os.environ.copy()
    env["PYTHONOPTIMIZE"] = "1"
    if probe == "mode_isolation":
        args = [sys.executable, "-m", _PROBE_MODULE, "a5", "tensormap_and_ringbuffer", "0", "mode_kernel"]
    elif probe == "host_ddr":
        args = [
            sys.executable,
            "-m",
            "tests.ut.py.hardware.test_host_ddr_capability",
            "a5",
            "tensormap_and_ringbuffer",
            "0",
        ]
    else:
        stateful_path = _PROJECT_ROOT / "tests/st/common/kernel_eager_state/test_stateful_calls.py"
        args = [
            sys.executable,
            "-c",
            "import runpy, sys; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')",
            str(stateful_path),
            "a5",
            "tensormap_and_ringbuffer",
            "0",
            "1",
            "0",
            "none",
        ]
    result = subprocess.run(
        args,
        cwd=_PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode != 0
    assert "__debug__=True" in result.stderr


def _run_program_callable_release(arch, runtime, device):
    """`chip_callable_buffers_` is shared with program registration, and a
    program context does not participate in the retained-owner protocol: its
    device is reset at finalize, so a record of a failed release would outlive
    the generation its address belonged to."""
    lib = _load(arch, "onboard", runtime)
    lib.simpler_register_callable.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    lib.simpler_register_callable.restype = ctypes.c_int
    lib.simpler_unregister_callable.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.simpler_unregister_callable.restype = ctypes.c_int
    aicpu, aicore, dispatcher = _binaries(arch, runtime)
    env = RuntimeEnv()
    faults = ctypes.CDLL(None)
    faults.bind_test_log.argtypes = [ctypes.c_void_p]
    faults.bind_test_log.restype = ctypes.c_int
    assert faults.bind_test_log(lib._handle) == 0
    faults.arm_destroy_failure_after.argtypes = [ctypes.c_int, ctypes.c_int]
    faults.destroy_attempts.restype = ctypes.c_int
    faults.free_failure_hits.restype = ctypes.c_int
    faults.watched_alloc_found.restype = ctypes.c_int
    image = _prepared_callable_image(arch, runtime)
    ctx = lib.create_device_context()
    assert ctx
    init_args = (
        ctx,
        device,
        aicpu,
        len(aicpu),
        aicore,
        len(aicore),
        dispatcher,
        len(dispatcher),
        ctypes.byref(env),
        None,
        0,
    )
    try:
        assert lib.simpler_init(*init_args) == 0
        empty = lib.committed_device_memory_ctx(ctx)
        assert lib.simpler_register_callable(ctx, 0, image) == 0
        uploaded = lib.committed_device_memory_ctx(ctx)
        assert uploaded > empty
        # `unregister_callable` performs exactly one rtFree, the callable
        # buffer's, and discards its result — so failing the next one fails
        # that release and the caller is told nothing.
        faults.arm_destroy_failure_after(4, 0)
        assert lib.simpler_unregister_callable(ctx, 0) == 0
        assert faults.destroy_attempts() == 1
        # Registering the same bytes must upload again: the failed release left
        # no entry, so the hash resolves to neither a freed address nor a block
        # awaiting a release retry. Committed memory is the discriminator — a
        # dedup hit would leave it unchanged.
        #
        # That re-upload is also the block the second half needs, so its free is
        # armed here: the callable buffer is the first allocation a registration
        # makes, and it stays registered, so finalize's cleanup loop is what
        # frees it.
        faults.arm_free_failure_for_next_alloc()
        assert lib.simpler_register_callable(ctx, 0, image) == 0
        assert faults.watched_alloc_found() == 1
        assert lib.committed_device_memory_ctx(ctx) > uploaded

        # The second branch: a failed free inside finalize's own cleanup loop,
        # which is not the release path above.
        assert lib.finalize_device(ctx) != 0
        assert faults.free_failure_hits() == 1
        # A failed teardown leaves an Unproven context. Clearing the callable
        # bookkeeping does not authorize reinitializing that handle.
        assert lib.simpler_init(*init_args) == PTO_RUNTIME_ERR_INVALID_STATE
        # The injected free failure is one-shot. Complete the outstanding
        # cleanup/reset explicitly instead of relying on process-exit cleanup
        # to make the device available to the next test process.
        assert lib.finalize_device(ctx) == 0
    finally:
        lib.destroy_device_context(ctx)


def _run_loader_unload_retry(arch, runtime, device, scenario):
    """The AICPU loader's binary is a kernel-context owner: a failed
    `rtsBinaryUnload` keeps its handle, reports the failure out of close, and
    holds off destruction until a retry succeeds. A kernel context borrows its
    device and never resets it, so nothing else can retire that binary."""
    lib = _load(arch, "onboard", runtime)
    lib.rtSetDevice.argtypes = [ctypes.c_int]
    lib.rtSetDevice.restype = ctypes.c_int
    assert lib.rtSetDevice(device) == 0
    aicpu, aicore, dispatcher = _binaries(arch, runtime)
    env = RuntimeEnv()
    faults = ctypes.CDLL(None)
    faults.bind_test_log.argtypes = [ctypes.c_void_p]
    faults.bind_test_log.restype = ctypes.c_int
    assert faults.bind_test_log(lib._handle) == 0
    faults.arm_unload_failures.argtypes = [ctypes.c_int]
    faults.unload_call_count.restype = ctypes.c_int
    faults.arm_func_lookup_failure.argtypes = [ctypes.c_int]
    ctx = lib.create_device_context()
    assert ctx
    init_args = (
        ctx,
        device,
        aicpu,
        len(aicpu),
        aicore,
        len(aicore),
        dispatcher,
        len(dispatcher),
        ctypes.byref(env),
        1,
    )
    try:
        if scenario == "init_rollback":
            # Symbol resolution fails after the binary is loaded, so `Init`
            # rolls back — and its rollback unload fails too. The handle is the
            # only thing naming a loaded binary, so init must not clear it.
            faults.arm_func_lookup_failure(1)
            faults.arm_unload_failures(1)
            assert lib.simpler_kernel_mode_init(*init_args) != 0
            assert faults.unload_call_count() == 1
            # The retained binary keeps the context from being destroyed, and
            # the close that retries the unload is what releases it. Whatever
            # else partial init left behind is released on that same close.
            assert lib.finalize_device(ctx) == 0
            assert faults.unload_call_count() == 2
        else:
            assert lib.simpler_kernel_mode_init(*init_args) == 0
            faults.arm_unload_failures(1)
            # Close reports the unload failure instead of swallowing it, and
            # stops before the allocator finalize so every other owner is still
            # reachable for the retry.
            assert lib.finalize_device(ctx) != 0
            assert faults.unload_call_count() == 1
            # Destruction is refused while the binary is loaded; it is not a
            # resource a borrowed-device context can abandon.
            lib.destroy_device_context(ctx)
            assert lib.finalize_device(ctx) == 0
            assert faults.unload_call_count() == 2
            assert lib.committed_device_memory_ctx(ctx) == 0
    finally:
        lib.destroy_device_context(ctx)
        _reset_caller_device(lib, device)


def _run_program_loader_unload(arch, runtime, device):
    """An ordinary unload failure retains its owner until a close retry succeeds."""
    lib = _load(arch, "onboard", runtime)
    aicpu, aicore, dispatcher = _binaries(arch, runtime)
    env = RuntimeEnv()
    faults = ctypes.CDLL(None)
    faults.bind_test_log.argtypes = [ctypes.c_void_p]
    faults.bind_test_log.restype = ctypes.c_int
    assert faults.bind_test_log(lib._handle) == 0
    faults.arm_unload_failures.argtypes = [ctypes.c_int]
    faults.unload_call_count.restype = ctypes.c_int
    ctx = lib.create_device_context()
    assert ctx
    init_args = (
        ctx,
        device,
        aicpu,
        len(aicpu),
        aicore,
        len(aicore),
        dispatcher,
        len(dispatcher),
        ctypes.byref(env),
        None,
        0,
    )
    destroyed = False
    try:
        assert lib.simpler_init(*init_args) == 0
        faults.arm_unload_failures(1)
        assert lib.finalize_device(ctx) != 0
        assert faults.unload_call_count() == 1
        assert lib.simpler_init(*init_args) == PTO_RUNTIME_ERR_INVALID_STATE
        assert faults.unload_call_count() == 1
        # Destruction retries the retained loader while its device is still live.
        lib.destroy_device_context(ctx)
        destroyed = True
        assert faults.unload_call_count() == 2
    finally:
        if not destroyed:
            lib.destroy_device_context(ctx)


def _run_program_loader_double_failure(arch, runtime, device, use_acl):
    """Unload and reset failures retain distinct, reachable close obligations.

    An unload retry must succeed before reset is attempted. A failed reset
    keeps the device identity and ACL ownership for the next close, without
    retrying an already unloaded binary.
    """
    lib = _load(arch, "onboard", runtime)
    lib.ensure_acl_ready_ctx.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ensure_acl_ready_ctx.restype = ctypes.c_int
    lib.simpler_execution_environment_releasable_ctx.argtypes = [ctypes.c_void_p]
    lib.simpler_execution_environment_releasable_ctx.restype = ctypes.c_int
    aicpu, aicore, dispatcher = _binaries(arch, runtime)
    env = RuntimeEnv()
    faults = ctypes.CDLL(None)
    faults.bind_test_log.argtypes = [ctypes.c_void_p]
    faults.bind_test_log.restype = ctypes.c_int
    assert faults.bind_test_log(lib._handle) == 0
    faults.arm_unload_failures.argtypes = [ctypes.c_int]
    faults.unload_call_count.restype = ctypes.c_int
    faults.arm_reset_failures.argtypes = [ctypes.c_int]
    faults.reset_call_count.restype = ctypes.c_int
    ctx = lib.create_device_context()
    assert ctx
    init_args = (
        ctx,
        device,
        aicpu,
        len(aicpu),
        aicore,
        len(aicore),
        dispatcher,
        len(dispatcher),
        ctypes.byref(env),
        None,
        0,
    )
    destroyed = False
    try:
        assert lib.simpler_init(*init_args) == 0
        if use_acl:
            # A5 must reuse its Program reference when a communicator requests ACL.
            assert lib.ensure_acl_ready_ctx(ctx, device) == 0
        faults.arm_unload_failures(1)
        faults.arm_reset_failures(1)
        assert lib.finalize_device(ctx) != 0
        assert faults.unload_call_count() == 1
        assert faults.reset_call_count() == 0
        assert lib.simpler_init(*init_args) == PTO_RUNTIME_ERR_INVALID_STATE
        # The second close unloads successfully, then reports the injected reset failure.
        assert lib.finalize_device(ctx) != 0
        assert faults.unload_call_count() == 2
        assert faults.reset_call_count() == 1
        assert lib.simpler_init(*init_args) == PTO_RUNTIME_ERR_INVALID_STATE
        # The third close releases only the outstanding device references.
        expected_resets = 2  # One failed reset and one successful retry.
        assert lib.finalize_device(ctx) == 0
        assert faults.unload_call_count() == 2
        assert faults.reset_call_count() == expected_resets
        if arch == "a5":
            assert lib.simpler_execution_environment_releasable_ctx(ctx) == 1
        assert lib.finalize_device(ctx) == 0
        assert faults.reset_call_count() == expected_resets
        lib.destroy_device_context(ctx)
        destroyed = True
        assert faults.unload_call_count() == 2
        assert faults.reset_call_count() == expected_resets
    finally:
        if not destroyed:
            lib.destroy_device_context(ctx)


@pytest.mark.parametrize("scenario", ["close_retry", "init_rollback"])
@pytest.mark.parametrize(("arch", "runtime"), _ONBOARD_CASES)
def test_loader_unload_failure_keeps_a_retryable_owner(arch, runtime, scenario, kernel_close_faults, request):
    """A failed `rtsBinaryUnload` must leave the loader holding its handle, on
    the close path and on the partial-init rollback path alike."""
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    env = dict(os.environ)
    env["LD_PRELOAD"] = str(kernel_close_faults) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            _PROBE_MODULE,
            arch,
            runtime,
            device,
            "loader_" + scenario,
        ],
        cwd=_PROJECT_ROOT,
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if scenario == "close_retry":
        assert "refusing to destroy an unclosed kernel context" in result.stdout + result.stderr


@pytest.mark.parametrize(("arch", "runtime"), _ONBOARD_CASES)
def test_program_loader_unload_failure_does_not_outlive_its_device(arch, runtime, kernel_close_faults, request):
    """The retained binary is unloaded before its owning device is reset."""
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    env = dict(os.environ)
    env["LD_PRELOAD"] = str(kernel_close_faults) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            _PROBE_MODULE,
            arch,
            runtime,
            device,
            "program_loader_unload",
        ],
        cwd=_PROJECT_ROOT,
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(("arch", "runtime"), _ONBOARD_CASES)
def test_program_callable_release_failure_leaves_no_stale_record(arch, runtime, kernel_close_faults, request):
    """A program-mode callable release whose device free fails must stay
    recoverable within that lifetime: the block leaks, but the content hash
    is registerable again. A subsequent failed finalize forbids handle reuse.

    On tensormap_and_ringbuffer because that is where a callable image is
    uploaded to the device at all — host_build_graph registers a host dlopen
    handle and carries no `chip_buffer_hash` to release.
    """
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    env = dict(os.environ)
    env["LD_PRELOAD"] = str(kernel_close_faults) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            _PROBE_MODULE,
            arch,
            runtime,
            device,
            "program_callable_release",
        ],
        cwd=_PROJECT_ROOT,
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("reset_arm", ["program", "acl"])
@pytest.mark.parametrize(("arch", "runtime"), _ONBOARD_CASES)
def test_program_loader_and_reset_failures_remain_retryable(arch, runtime, reset_arm, kernel_close_faults, request):
    """Each failed close stage stays retryable without repeating completed stages."""
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    env = dict(os.environ)
    env["LD_PRELOAD"] = str(kernel_close_faults) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            _PROBE_MODULE,
            arch,
            runtime,
            device,
            "program_double_" + reset_arm,
        ],
        cwd=_PROJECT_ROOT,
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


class NativeRunProvenance(ctypes.Structure):
    _fields_ = [
        ("owner_instance_id", ctypes.c_uint8 * 8),
        ("chip_rank", ctypes.c_uint32),
        ("capture_index", ctypes.c_uint32),
        ("task_slot", ctypes.c_uint32),
        ("group_index", ctypes.c_uint32),
        ("group_size", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class NativeRunDescriptor(ctypes.Structure):
    _fields_ = [
        ("pipeline_slot", ctypes.c_uint32),
        ("arena_bank", ctypes.c_uint32),
        ("run_id", ctypes.c_uint64),
        ("generation", ctypes.c_uint64),
        ("dispatch_id", ctypes.c_uint64),
        ("accepted_state", ctypes.POINTER(ctypes.c_int32)),
        ("accepted_value", ctypes.c_int32),
        ("joinable_boundary", ctypes.c_uint32),
        ("provenance", NativeRunProvenance),
        ("ccu_workspace_addr", ctypes.c_uint64),
        ("wait_owner", ctypes.c_void_p),
    ]


def test_native_run_descriptor_matches_c_header(tmp_path):
    fields = [name for name, _ in NativeRunDescriptor._fields_]
    source = '#include <cstdio>\n#include "runtime_c_api.h"\nint main() {\n'
    source += 'std::printf("%zu", sizeof(NativeRunDescriptor));\n'
    for name in fields:
        source += f'std::printf(" %zu", offsetof(NativeRunDescriptor, {name}));\n'
    source += "}\n"
    binary = tmp_path / "descriptor_layout"
    subprocess.run(
        ["c++", "-std=c++17", "-x", "c++", "-I" + str(_PROJECT_ROOT / "src/common/worker"), "-o", str(binary), "-"],
        input=source,
        text=True,
        capture_output=True,
        check=True,
    )
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    expected = [ctypes.sizeof(NativeRunDescriptor)]
    expected.extend(getattr(NativeRunDescriptor, name).offset for name in fields)
    assert [int(value) for value in result.stdout.split()] == expected


class _CallerContexts:
    """Two real contexts on one device, both owned by the test caller."""

    def __init__(self, lib, device):
        self.lib, self.device = lib, device
        lib.aclrtGetCurrentContext.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.aclrtCreateContext.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        lib.aclrtSetCurrentContext.argtypes = [ctypes.c_void_p]
        lib.aclrtDestroyContext.argtypes = [ctypes.c_void_p]
        lib.simpler_unregister_callable.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self.owner, self.alternate = ctypes.c_void_p(), ctypes.c_void_p()
        assert lib.aclrtGetCurrentContext(ctypes.byref(self.owner)) == 0

    def open_alternate(self):
        alternate = ctypes.c_void_p()
        assert self.lib.aclrtCreateContext(ctypes.byref(alternate), self.device) == 0
        self.alternate = alternate
        assert self.alternate.value != self.owner.value
        assert self.lib.aclrtSetCurrentContext(self.owner) == 0

    @contextmanager
    def other(self):
        assert self.lib.aclrtSetCurrentContext(self.alternate) == 0
        try:
            current_device = ctypes.c_int(-1)
            assert self.lib.aclrtGetDevice(ctypes.byref(current_device)) == 0
            assert current_device.value == self.device
            yield
        finally:
            current = ctypes.c_void_p()
            query_rc = self.lib.aclrtGetCurrentContext(ctypes.byref(current))
            assert self.lib.aclrtSetCurrentContext(self.owner) == 0
            assert query_rc == 0
            assert current.value == self.alternate.value  # simpler must not switch it back

    def close(self):
        if self.alternate.value:
            assert self.lib.aclrtDestroyContext(self.alternate) == 0
            assert self.lib.aclrtSetCurrentContext(self.owner) == 0


def _native_run_storage(lib):
    lib.simpler_register_callable.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    lib.simpler_register_callable.restype = ctypes.c_int
    for name in ("get_runtime_size", "get_runtime_alignment"):
        getattr(lib, name).restype = ctypes.c_size_t
    size, alignment = lib.get_runtime_size(), lib.get_runtime_alignment()
    storage = ctypes.create_string_buffer(size + alignment)
    run = (ctypes.addressof(storage) + alignment - 1) & -alignment
    lib.simpler_prepare_run.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(CallConfig),
        ctypes.POINTER(NativeRunDescriptor),
    ]
    lib.simpler_prepare_caller_run.argtypes = lib.simpler_prepare_run.argtypes
    for name in ("simpler_finalize_run", "simpler_launch_run"):
        getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    return storage, run


@pytest.mark.parametrize(("arch", "runtime"), _SIM_CASES)
def test_peer_cancel_binding_refuses_invalid_or_unsupported_runtime(arch, runtime):
    lib = _load(arch, "sim", runtime)
    lib.simpler_bind_peer_cancel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
    lib.simpler_bind_peer_cancel.restype = ctypes.c_int
    storage = ctypes.create_string_buffer(b"unprepared native owner")
    before = bytes(storage)
    request = ctypes.c_int32(0)
    supported = arch == "a2a3" and runtime == "tensormap_and_ringbuffer"
    expected = PTO_RUNTIME_ERR_INVALID_STATE if supported else PTO_RUNTIME_ERR_UNSUPPORTED
    for _ in range(2):
        assert lib.simpler_bind_peer_cancel(None, storage, ctypes.byref(request)) == expected
        assert bytes(storage) == before
        assert request.value == 0


def _run_borrowed_prepare(arch, runtime, device, release_failure=False):  # noqa: PLR0915 -- one process owns the faulted context through exit
    from simpler.task_interface import (  # noqa: PLC0415
        AddressSpace,
        ArgDirection,
        ChipStorageTaskArgs,
        ChipTensor,
        DataType,
        TensorTransfer,
    )

    lib = _load(arch, "onboard", runtime)
    faults = ctypes.CDLL(None)
    release_unproven = False
    faults.set_binding_release_result.argtypes = [ctypes.c_void_p, ctypes.c_int]
    release_function = ctypes.cast(lib.release_run_bindings_impl, ctypes.c_void_p)
    faults.set_binding_release_result(release_function, 0)
    faults.set_publication_result.argtypes = [ctypes.c_void_p, ctypes.c_int]
    publication_function = ctypes.cast(lib.publish_run_image_impl, ctypes.c_void_p)
    faults.set_publication_result(publication_function, 0)
    faults.bind_test_log.argtypes = [ctypes.c_void_p]
    assert faults.bind_test_log(lib._handle) == 0
    faults.force_current_device.argtypes = [ctypes.c_int]
    faults.acl_call_count.argtypes = [ctypes.c_int]
    lib.rtSetDevice.argtypes = [ctypes.c_int]
    assert lib.rtSetDevice(device) == 0
    contexts = _CallerContexts(lib, device)
    contexts.open_alternate()
    faults.arm_acl_guard()
    env = RuntimeEnv()
    config = CallConfig()
    config.has_outer_calendar_hash = 1
    aicpu, aicore, dispatcher = _binaries(arch, runtime)
    ctx = lib.create_device_context()
    assert ctx
    run = None
    prepared = False
    try:
        assert (
            lib.simpler_kernel_mode_init(
                ctx,
                device,
                aicpu,
                len(aicpu),
                aicore,
                len(aicore),
                dispatcher,
                len(dispatcher),
                ctypes.byref(env),
                1,
            )
            == 0
        )
        image = _prepared_callable_image(
            arch,
            runtime,
            signature=[ArgDirection.INOUT, ArgDirection.SCALAR, ArgDirection.SCALAR],
            function="kernel_call_orchestration",
        )
        assert lib.simpler_kernel_mode_prepare_callable(ctx, 0, image, len(image)) == 0
        _storage, run = _native_run_storage(lib)
        descriptor = NativeRunDescriptor(generation=1)

        def prepare(args):
            return lib.simpler_prepare_run(ctx, run, 0, args.__ptr__(), ctypes.byref(config), ctypes.byref(descriptor))

        def arguments(addr, space, transfer):
            args = ChipStorageTaskArgs()
            args.add_tensor(ChipTensor.make(addr, (1,), DataType.INT32, address_space=space), transfer=transfer)
            args.add_scalar(7)
            args.add_scalar(int(space == AddressSpace.HOST))
            return args

        # A forbidden host input is unreadable. Refusal must precede both its
        # consumption and any metadata publication or device allocation.
        invalid = arguments(1, AddressSpace.HOST, TensorTransfer.H2D)
        committed = lib.committed_device_memory_ctx(ctx)
        copies = faults.copy_call_count()
        assert prepare(invalid) == PTO_RUNTIME_ERR_INVALID_ARGUMENT
        assert lib.committed_device_memory_ctx(ctx) == committed
        assert faults.copy_call_count() == copies
        assert ctypes.string_at(run, 8) == bytes(8)

        # A DEVICE address is opaque to host preparation. No execution follows,
        # so this unmapped address must never be dereferenced by either side.
        device_args = arguments(0x1000, AddressSpace.DEVICE, TensorTransfer.NONE)
        with contexts.other():
            copies = faults.copy_call_count()
            committed = lib.committed_device_memory_ctx(ctx)
            rc = prepare(device_args)
            prepared = rc == 0
            assert rc == PTO_RUNTIME_ERR_INVALID_STATE, rc
            assert lib.simpler_kernel_mode_prepare_callable(ctx, 1, image, len(image)) == PTO_RUNTIME_ERR_INVALID_STATE
            assert lib.simpler_unregister_callable(ctx, 0) == PTO_RUNTIME_ERR_INVALID_STATE
            assert faults.copy_call_count() == copies
            assert lib.committed_device_memory_ctx(ctx) == committed
            assert ctypes.string_at(run, 8) == bytes(8)
        faults.force_current_device(-1)
        assert prepare(device_args) == PTO_RUNTIME_ERR_INVALID_STATE
        assert ctypes.string_at(run, 8) == bytes(8)
        faults.force_current_device(-2)
        # A warmed slot reuses its handshake; host image publication still has
        # a per-run rollback boundary that must release its bindings.
        faults.set_publication_result(publication_function, -4321)
        assert prepare(device_args) == -4321
        assert faults.publication_call_count() == 1
        assert faults.actual_publication_rc() == 0
        faults.set_publication_result(publication_function, 0)
        receipt = (ctypes.c_uint64 * 3).from_address(run)
        release_magic = receipt[0]
        assert release_magic != 0 and receipt[1:] == [ctx, run]
        for _ in range(2):
            assert prepare(device_args) == 0
            prepared = True
            assert lib.finalize_device(ctx) != 0
            committed = lib.committed_device_memory_ctx(ctx)
            copies = faults.copy_call_count()
            auto_id = ctypes.c_int32(99)
            assert lib.simpler_register_callable(ctx, 1, image) == PTO_RUNTIME_ERR_INTERNAL
            assert lib.simpler_kernel_mode_prepare_callable(ctx, 1, image, len(image)) == PTO_RUNTIME_ERR_INTERNAL
            assert (
                lib.simpler_register_callable_v2(ctx, image, len(image), ctypes.byref(auto_id))
                == PTO_RUNTIME_ERR_INTERNAL
            )
            assert auto_id.value == -1
            assert lib.simpler_unregister_callable(ctx, 0) == PTO_RUNTIME_ERR_INTERNAL
            assert lib.committed_device_memory_ctx(ctx) == committed
            assert faults.copy_call_count() == copies
            assert lib.simpler_launch_run(ctx, run) == PTO_RUNTIME_ERR_INVALID_STATE
            with contexts.other():
                committed = lib.committed_device_memory_ctx(ctx)
                assert lib.simpler_finalize_run(ctx, run) == PTO_RUNTIME_ERR_INVALID_STATE
                assert lib.committed_device_memory_ctx(ctx) == committed
            faults.force_current_device(-1)
            assert lib.simpler_finalize_run(ctx, run) == PTO_RUNTIME_ERR_INVALID_STATE
            faults.force_current_device(-2)
            assert lib.simpler_finalize_run(ctx, run) == 0
            prepared = False
            assert receipt[0] == release_magic and receipt[1:] == [ctx, run]

        host_value = ctypes.c_int32(11)
        host_args = arguments(ctypes.addressof(host_value), AddressSpace.HOST, TensorTransfer.NONE)
        for expected in (18, 25):
            rc = prepare(host_args)
            if runtime == "host_build_graph":
                assert rc == 0
                prepared = True
                assert host_value.value == expected  # fresh host orchestration on every call
                assert lib.simpler_finalize_run(ctx, run) == 0
                prepared = False
            else:
                assert rc != 0
                assert host_value.value == 11
        with contexts.other():
            committed = lib.committed_device_memory_ctx(ctx)
            assert lib.finalize_device(ctx) == PTO_RUNTIME_ERR_INVALID_STATE
            assert lib.committed_device_memory_ctx(ctx) == committed
        if release_failure:
            faults.set_binding_release_result(release_function, -4324)
            if runtime == "host_build_graph":
                faults.set_publication_result(publication_function, -4321)
            release_unproven = True
            prepare_rc = prepare(device_args if runtime == "host_build_graph" else host_args)
            assert prepare_rc == -4324, prepare_rc
            assert faults.binding_release_call_count() == 1
            assert faults.actual_binding_release_rc() == 0
            if runtime == "host_build_graph":
                assert faults.publication_call_count() == 1
                assert faults.actual_publication_rc() == 0
            # Destruction alone is not a successful input-release verdict.
            assert ctypes.string_at(run, 8) == bytes(8)
    finally:
        faults.force_current_device(-2)
        if prepared:
            assert lib.simpler_finalize_run(ctx, run) == 0
        if not release_unproven:
            assert lib.finalize_device(ctx) == 0
            assert lib.committed_device_memory_ctx(ctx) == 0
            lib.destroy_device_context(ctx)
            contexts.close()
        # An injected nonzero release result supplies no retirement permission.
        # The raw context and caller context remain owned until process exit.
        assert [faults.acl_call_count(i) for i in range(8)] == [0] * 8
        if not release_unproven:
            faults.disarm_acl_guard()
            _reset_caller_device(lib, device)


@pytest.mark.parametrize(
    ("arch", "runtime"),
    [
        pytest.param(arch, runtime, marks=[pytest.mark.requires_hardware, pytest.mark.platforms([arch])])
        for arch in _ARCHES
        for runtime in _RUNTIMES
    ],
)
@pytest.mark.parametrize("release_failure", [False, True])
def test_borrowed_context_uses_per_call_prepare_and_finalize(
    arch, runtime, kernel_close_faults, prepare_release_faults, request, release_failure
):
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    env = dict(os.environ)
    env["LD_PRELOAD"] = str(kernel_close_faults) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    env["LD_PRELOAD"] = str(prepare_release_faults) + ":" + env["LD_PRELOAD"]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            _PROBE_MODULE,
            arch,
            runtime,
            device,
            "borrowed_prepare_failed_release" if release_failure else "borrowed_prepare",
        ],
        cwd=_PROJECT_ROOT,
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("arch", "runtime"),
    [
        pytest.param(arch, runtime, marks=[pytest.mark.requires_hardware, pytest.mark.platforms([arch])])
        for arch in _ARCHES
        for runtime in _RUNTIMES
    ],
)
@pytest.mark.parametrize("refusal_phase", ["prepare", "launch"])
@pytest.mark.parametrize("borrowed", [False, True])
def test_pre_execution_refusal_retries_through_public_worker(
    arch, runtime, kernel_close_faults, prepare_release_faults, request, refusal_phase, borrowed
):
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    env = dict(os.environ)
    env["LD_PRELOAD"] = str(kernel_close_faults) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    env["LD_PRELOAD"] = str(prepare_release_faults) + ":" + env["LD_PRELOAD"]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            _PROBE_MODULE,
            arch,
            runtime,
            device,
            "public_" + refusal_phase + "_retry",
            str(int(borrowed)),
        ],
        cwd=_PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    _require_assertions_enabled()
    if sys.argv[4] == "program_auto_register":
        _run_program_auto_register(sys.argv[1], sys.argv[2])
    elif sys.argv[4] == "program_auto_register_threads":
        _run_program_auto_register_threads(sys.argv[1], sys.argv[2])
    elif sys.argv[4] == "auto_register":
        _run_auto_prepare(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    elif sys.argv[4].startswith("mode_init_rollback_"):
        _run_mode_isolation_init_rollback(
            sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4][len("mode_init_rollback_") :]
        )
    elif sys.argv[4].startswith("mode_"):
        _run_mode_isolation(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4][len("mode_") :])
    elif sys.argv[4] in ("public_prepare_retry", "public_launch_retry"):
        from tests.st.common.kernel_eager_state.test_stateful_calls import _run

        _run(
            sys.argv[1],
            sys.argv[2],
            int(sys.argv[3]),
            bool(int(sys.argv[5])),
            False,
            128 << 20,
            refusal_phase="launch" if sys.argv[4] == "public_launch_retry" else "prepare",
        )
    elif sys.argv[4] == "acl_only_caller_memory":
        _run_acl_only_caller_memory(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[4] == "borrowed_bringup":
        _run_borrowed_bringup(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    elif sys.argv[4].startswith("borrowed_prepare"):
        _run_borrowed_prepare(
            sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == "borrowed_prepare_failed_release"
        )
    elif sys.argv[4] == "program_callable_release":
        _run_program_callable_release(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    elif sys.argv[4] == "program_loader_unload":
        _run_program_loader_unload(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    elif sys.argv[4].startswith("program_double_"):
        _run_program_loader_double_failure(
            sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == "program_double_acl"
        )
    elif sys.argv[4].startswith("loader_"):
        _run_loader_unload_retry(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4][len("loader_") :])
    else:
        _run_lifecycle_retry(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])


def test_borrowed_bringup_resets_device_when_context_creation_returns_null(monkeypatch):
    events = []

    class FakeLib:
        def __init__(self, *, ctx_value, kernel_init_rc=0, finalize_rc=0):
            self._ctx_value = ctx_value
            self._kernel_init_rc = kernel_init_rc
            self._finalize_rc = finalize_rc
            self.rtSetDevice = lambda dev: (events.append(("set_device", dev)), 0)[1]
            self.create_device_context = lambda: (events.append(("create_ctx", self._ctx_value)), self._ctx_value)[1]
            self.simpler_kernel_mode_init = lambda *_a: (
                events.append(("kernel_init", self._kernel_init_rc)),
                self._kernel_init_rc,
            )[1]
            self.finalize_device = lambda c: (events.append(("finalize", c)), self._finalize_rc)[1]
            self.destroy_device_context = lambda c: events.append(("destroy", c))
            self.rtDeviceReset = lambda dev: (events.append(("reset", dev)), 0)[1]

    monkeypatch.setattr(sys.modules[__name__], "_binaries", lambda _a, _r: (b"a", b"b", b"c"))

    for null_ctx in (None, 0):
        events.clear()
        fake = FakeLib(ctx_value=null_ctx)
        monkeypatch.setattr(sys.modules[__name__], "_load", lambda _a, _m, _r, f=fake: f)
        with pytest.raises(AssertionError):
            _run_borrowed_bringup("a5", "tensormap_and_ringbuffer", 3)
        assert events == [("set_device", 3), ("create_ctx", null_ctx), ("reset", 3)]

    events.clear()
    fake_unclosed = FakeLib(ctx_value=0xBEEF, kernel_init_rc=-1, finalize_rc=-1)
    monkeypatch.setattr(sys.modules[__name__], "_load", lambda _a, _m, _r, f=fake_unclosed: f)
    with pytest.raises(AssertionError):
        _run_borrowed_bringup("a5", "tensormap_and_ringbuffer", 3)
    assert events == [
        ("set_device", 3),
        ("create_ctx", 0xBEEF),
        ("kernel_init", -1),
        ("finalize", 0xBEEF),
        ("destroy", 0xBEEF),
    ]
