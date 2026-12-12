# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""SceneTestCase framework — unified scene test infrastructure.

``@scene_test`` decorator + ``SceneTestCase`` base class.
pytest: ``pytest --platform a2a3sim``
standalone: ``python test_xxx.py -p a2a3sim``

A scene test class declares three things:
  CALLABLE: what to compile/prepare
    L2: orchestration (C++ source) + incores (C++ kernels)
    L3: orchestration (Python DAG fn) + callables (ChipCallable + SubCallable)
  CASES: how to run (per-case platform, config, params)
  generate_args / compute_golden: data + golden comparison
"""

from __future__ import annotations

import gc
import inspect
import json
import logging
import os
import platform as host_platform
import sys
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from enum import IntEnum
from functools import cache, cached_property
from pathlib import Path
from typing import Any, NamedTuple, TypedDict

from .compile_pool import compile_slot, current_compile_workers
from .log_config import DEFAULT_LOG_LEVEL, LOG_LEVEL_CHOICES, TIMING, configure_logging
from .pto_isa import ensure_pto_isa_root
from .scene_test_cache import (
    compile_artifact_key,
    compile_incore_artifact_key,
    get_or_compile,
    get_or_compile_incore,
)

logger = logging.getLogger(__name__)

_compile_cache: dict[tuple, object] = {}

_CASE_CONFIG_KEYS = frozenset(
    {"aicpu_thread_num", "runtime_env", "device_count", "num_sub_workers", "launch_depth", "pipeline_depth"}
)
_TORCH_BACKEND_AUTOLOAD_ENV = "TORCH_DEVICE_BACKEND_AUTOLOAD"
_TORCH_BACKEND_AUTOLOAD_VALUE_LIMIT = 64
_RUNTIME_ENV_KEYS = frozenset({"ring_task_window", "ring_heap", "ring_dep_pool"})


class _CoreSwimlaneOptions(TypedDict, total=False):
    enable_core_swimlane: bool
    core_swimlane_ring_size_mib: int


class _DiagnosticOptions(NamedTuple):
    chip_swimlane: int
    core_swimlane: bool
    dump_args: int
    pmu: int
    dep_gen: bool
    scope_stats: bool
    swimlane_overhead: bool


# Args-dump modes, mirroring DumpArgsLevel in
# src/common/platform/include/common/args_dump.h. The CLI spells the mode by
# name because the three modes are two independent choices — which tasks reach
# the manifest, and which of those write payload — rather than a dial. The
# wire field stays the int, ordered so each value is a strict superset of the
# one below it.
DUMP_ARGS_MODES = {"off": 0, "partial": 1, "hybrid": 2, "full": 3}


def dump_args_level(mode) -> int:
    """Resolve a ``--dump-args`` mode name to its ``DumpArgsLevel`` value."""
    if isinstance(mode, int):
        return mode
    try:
        return DUMP_ARGS_MODES[mode]
    except KeyError:
        raise ValueError(f"unknown --dump-args mode {mode!r} (expected one of {', '.join(DUMP_ARGS_MODES)})") from None


def add_wse_trace_options(add):
    add("--enable-memory-trace", action="store_true", help="Record wsesim data accesses")
    add("--enable-sync-trace", action="store_true", help="Record wsesim kernel synchronization SRAM accesses")


def _validate_diagnostic_flags(*, chip_swimlane: int, swimlane_overhead: bool) -> None:
    """Reject diagnostic combinations that can never produce their artifact.

    Raises ``ValueError``; each CLI front-end translates it into that
    front-end's own usage error (``parser.error`` standalone,
    ``pytest.UsageError`` under pytest).
    """
    if swimlane_overhead and not chip_swimlane:
        raise ValueError("--enable-swimlane-overhead requires --enable-chip-swimlane")


def effective_diagnostic_options(
    rounds: int,
    *,
    chip_swimlane: int,
    core_swimlane: bool = False,
    dump_args: int,
    pmu: int,
    dep_gen: bool,
    scope_stats: bool,
    swimlane_overhead: bool,
    warn: bool = True,
) -> _DiagnosticOptions:
    """Return the diagnostics that may run for the requested round count."""
    _validate_diagnostic_flags(chip_swimlane=chip_swimlane, swimlane_overhead=swimlane_overhead)
    if rounds <= 1:
        return _DiagnosticOptions(chip_swimlane, core_swimlane, dump_args, pmu, dep_gen, scope_stats, swimlane_overhead)

    disabled = (
        ("chip swimlane", chip_swimlane),
        ("Core Swimlane", core_swimlane),
        ("args dump", dump_args),
        ("PMU", pmu),
        ("dep_gen", dep_gen),
        ("scope_stats", scope_stats),
        ("swimlane overhead", swimlane_overhead),
    )
    for name, enabled in disabled:
        if warn and enabled:
            logger.warning("%s disabled: --rounds > 1", name)
    return _DiagnosticOptions(0, False, 0, 0, False, False, False)


@cache
def _log_torch_backend_autoload_once() -> None:
    """Record torch backend autoload configuration and module state once."""
    raw_setting = os.environ.get(_TORCH_BACKEND_AUTOLOAD_ENV)
    if raw_setting is None:
        setting = "unset"
    elif raw_setting in {"0", "1"}:
        setting = raw_setting
    else:
        setting = "invalid"
    raw_truncated = raw_setting is not None and len(raw_setting) > _TORCH_BACKEND_AUTOLOAD_VALUE_LIMIT
    raw_value = None if raw_setting is None else raw_setting[:_TORCH_BACKEND_AUTOLOAD_VALUE_LIMIT]
    raw_json = json.dumps(raw_value, ensure_ascii=True)
    # torch._is_device_backend_autoload_enabled() uses getenv(..., "1") == "1".
    effective = "enabled" if (raw_setting is None or raw_setting == "1") else "disabled"

    # SceneTest configures TIMING on "simpler"; the module logger filters this level.
    logging.getLogger("simpler").log(
        TIMING,
        "torch_backend_autoload setting=%s raw=%s raw_truncated=%s effective=%s torch_imported=%s torch_npu_loaded=%s",
        setting,
        raw_json,
        str(raw_truncated).lower(),
        effective,
        str("torch" in sys.modules).lower(),
        str("torch_npu" in sys.modules).lower(),
    )


def log_torch_backend_autoload_once() -> None:
    """Emit the shared autoload-state record from a standalone driver."""
    _log_torch_backend_autoload_once()


def standalone_pytest_options(request) -> dict:
    """Forward the common scene-test CLI surface through a thin pytest wrapper."""
    getoption = request.config.getoption
    return {
        "rounds": getoption("--rounds", default=1),
        "skip_golden": getoption("--skip-golden", default=False),
        "enable_chip_swimlane": getoption("--enable-chip-swimlane", default=0) or 0,
        "dump_args": dump_args_level(getoption("--dump-args", default="off")),
        "enable_pmu": getoption("--enable-pmu", default=0),
        "enable_core_swimlane": getoption("--enable-core-swimlane", default=False),
        "core_swimlane_ring_size_mib": getoption("--core-swimlane-ring-size-mib", default=0),
        "enable_dep_gen": getoption("--enable-dep-gen", default=False),
        "enable_scope_stats": getoption("--enable-scope-stats", default=False),
        "enable_swimlane_overhead": getoption("--enable-swimlane-overhead", default=False),
    }


def _pto_isa_compile_cache_token() -> str:
    """Pin SHA included in session compile-cache keys.

    ``ensure_pto_isa_root()`` always resolves the managed checkout, but the
    session cache previously keyed only on (qualname, platform, runtime). A
    mid-session pin bump could then reuse kernels built against the old ISA.
    """
    from .pto_isa import read_pto_isa_pin  # noqa: PLC0415

    return read_pto_isa_pin()


def l3_compile_cache_key(module: str, qualname: str, name: str, platform: str, runtime: str) -> tuple:
    """Session compile-cache key for an L3 orchestration entry.

    Every L3 compile path (scene-test ``test_run``, standalone worker, the
    ``st_worker`` pytest fixture) keys ``_compile_cache`` through here so they
    share one entry per orchestration; a divergent key format recompiles the
    same kernels once per path. The pin token pins the key to the current
    pto-isa revision.
    """
    return (module, qualname, name, platform, runtime, _pto_isa_compile_cache_token())


def clear_compile_cache() -> None:
    """Drop every cached ``ChipCallable`` and force a GC pass.

    The cache keeps nanobind-owned ``ChipCallable`` instances alive for the
    whole pytest session. Module-level dicts are cleared by Python in an
    order that can outlive the nanobind module destructor, which then
    prints ``leaked N instances of type _task_interface.ChipCallable`` to
    stderr at interpreter shutdown. Call this from ``pytest_sessionfinish``
    (and other session-end paths) so the instances die while the nanobind
    module is still wired up.
    """
    _compile_cache.clear()
    gc.collect()


# Goldens are torch reference implementations built from per-tile Python loops —
# thousands of small slice, matmul and reduce calls per case. torch defaults its
# intra-op pool to the core count, so on a many-core host every one of those
# calls pays a fork/join across hundreds of threads to move a few KiB. Measured
# on a 320-core box with qwen3_14b_decode's 40-layer golden (3584 slice ops per
# layer): 6.35 s per layer at 320 threads against 1.05 s at 4 and 1.07 s at 8,
# so the pool costs 5-8x more than the work. The curve is flat from 4 to 16 and
# turns back up below 4, hence the cap below.
#
# Results are unaffected: the same fixture golden-computed at 320 and at 8
# threads is bit-identical across `out`, `k_cache` and `v_cache`.
def _class_wants_sdma(cls) -> bool:
    """True when the SceneTestCase requests a Worker-global SDMA workspace.

    ``@pytest.mark.sdma`` owns test selection and ordering. Its optional
    ``worker_workspace=False`` argument keeps those marker semantics while the
    test uses a platform-provisioned communication-domain workspace.

    Read from ``cls.pytestmark`` rather than a pytest item so the standalone
    ``python test_x.py`` path sees the same declaration the pytest path does.
    """
    for marker in getattr(cls, "pytestmark", ()):
        if getattr(marker, "name", None) == "sdma":
            return bool(getattr(marker, "kwargs", {}).get("worker_workspace", True))
    return False


def _class_pipeline_depth(cls, cases) -> int:
    """The one native run-resource capacity a class asks for, or zero when it asks for none.

    `pipeline_depth` belongs to the Worker and is granted before its first run, so a class whose
    cases disagree has no single answer. The pytest fixture refuses the same mix for the same
    reason; this is the standalone path's copy of that rule, which is why the message matches.
    """
    requested = {int(c.get("config", {}).get("pipeline_depth", 0)) for c in cases}
    if len(requested) > 1:
        raise SystemExit(
            f"{cls.__name__} mixes pipeline_depth values {sorted(requested)} across its cases; "
            f"pipeline_depth applies to the whole Worker, so split them into one class per capacity"
        )
    return requested.pop() if requested else 0


def _scene_admission_kwargs(cls, cases) -> dict:
    """Preserve explicit scene controls, or omit every control for a default-mode scene."""
    controls = {"pipeline_depth", "launch_depth", "pending_run_depth", "workspace_budget_bytes"}
    if getattr(cls, "_st_automatic_admission", False):
        if cls._st_level != 3:
            raise ValueError("automatic_admission scene metadata requires level 3")
        for case in cases:
            contradictory = controls.intersection(case.get("config", {}))
            if contradictory:
                raise ValueError(f"{cls.__name__} automatic_admission contradicts {sorted(contradictory)}")
        return {}
    depths = {int(c.get("config", {}).get("launch_depth", 1)) for c in cases}
    if len(depths) > 1:
        raise SystemExit(
            f"{cls.__name__} mixes launch_depth values {sorted(depths)} across its cases; "
            "launch_depth applies to the whole Worker, so split them into one class per depth"
        )
    capacity = _class_pipeline_depth(cls, cases)
    return {"launch_depth": depths.pop() if depths else 1, **({"pipeline_depth": capacity} if capacity else {})}


def _standalone_worker_groups(selected_by_cls):
    """The classes that may share one Worker, keyed by runtime, level, capacity, retention and cold-start owner.

    Capacity is part of the key rather than something reconciled after grouping: a Worker's
    `pipeline_depth` is granted once, before its first run, so classes that ask for different
    numbers cannot share one. Partitioning here runs every class of a mixed module against the
    capacity it asked for, instead of handing the whole module the smallest of them.

    Cross-run diagnostic retention is in the key for the same reason and one more: it is also
    granted once, and it changes what `run()` returning means — with it on, a diagnostic
    artifact is not written until `flush_diagnostics()`. A class that never asked for it must
    not be moved onto that path by a neighbour that did.
    """
    # Automatic scenes measure cold startup, so each class owns a fresh Worker.
    groups: dict[tuple[str, int, int, bool, type | None], list[type]] = {}
    for cls, cases in selected_by_cls.items():
        key = (
            cls._st_runtime,
            cls._st_level,
            _class_pipeline_depth(cls, cases),
            bool(getattr(cls, "_st_collect_across_runs", False)),
            cls if getattr(cls, "_st_automatic_admission", False) else None,
        )
        groups.setdefault(key, []).append(cls)
    return groups


_GOLDEN_MAX_THREADS = 8


@contextmanager
def _golden_thread_cap():
    """Cap torch's intra-op threads for the duration of a golden computation.

    Only ever lowers the limit — a caller who already asked for fewer keeps
    theirs. Restores the previous value on the way out, including on exception,
    so nothing else in the session inherits the cap.
    """
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        yield
        return

    previous = torch.get_num_threads()
    target = min(_GOLDEN_MAX_THREADS, previous)
    if target == previous:
        yield
        return
    torch.set_num_threads(target)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


# ---------------------------------------------------------------------------
# Spec types
# ---------------------------------------------------------------------------


class SceneTestLevel(IntEnum):
    CHIP = 2
    NODE = 3
    NETWORK1 = 4


def _normalize_scene_level(level: int | SceneTestLevel) -> SceneTestLevel:
    try:
        return SceneTestLevel(level)
    except ValueError as e:
        supported = ", ".join(str(int(member)) for member in SceneTestLevel)
        raise ValueError(f"Unsupported scene test level {level!r}; expected one of: {supported}") from e


def scene_level(level: int | SceneTestLevel):
    """Decorator attaching scene-test level metadata to a class or function."""
    normalized = _normalize_scene_level(level)

    def decorator(obj):
        obj._st_level = normalized
        return obj

    return decorator


class TensorArg(NamedTuple):
    """Named CPU tensor, optionally kept as child memory for the whole L2 case."""

    name: str
    value: Any  # torch.Tensor
    child_memory: bool = False
    transfer: Any = None  # TensorTransfer; None retains the location default


class Scalar(NamedTuple):
    """Scalar argument spec (ctypes scalar)."""

    name: str
    value: Any  # ctypes.c_float, ctypes.c_int64, etc.


# ---------------------------------------------------------------------------
# TaskArgsBuilder — ordered container with named access
# ---------------------------------------------------------------------------


class TaskArgsBuilder:
    """Test-side task arguments container.

    Maintains insertion order (tensors before scalars) and provides
    attribute access by name for use in compute_golden.

    Usage::

        args = TaskArgsBuilder(
            TensorArg("a", torch.full((N,), 2.0)),
            TensorArg("b", torch.full((N,), 3.0)),
            TensorArg("f", torch.zeros(N)),
            Scalar("scale", ctypes.c_float(1.5)),
        )
        args.a  # → tensor
        args.f[:] = args.a + args.b  # in compute_golden
    """

    def __init__(self, *specs):
        self._specs: list = []
        self._data: dict[str, Any] = {}
        self._has_scalar = False
        for spec in specs:
            if isinstance(spec, TensorArg):
                self._add_tensor(spec)
            elif isinstance(spec, Scalar):
                self._add_scalar(spec)

    def add_tensor(self, name: str, value: Any, *, child_memory=False, transfer=None) -> None:
        """Add a tensor. Must be called before any add_scalar."""
        self._add_tensor(TensorArg(name, value, child_memory, transfer))

    def add_scalar(self, name: str, value: Any) -> None:
        """Add a scalar. After this, add_tensor is not allowed."""
        self._add_scalar(Scalar(name, value))

    def _add_tensor(self, spec: TensorArg) -> None:
        # Names are this container's lookup keys, so reject a bad name before any
        # mutation — a rejected add leaves the builder untouched.
        self._reject_bad_name(spec.name)
        if self._has_scalar:
            raise ValueError("Cannot add tensor after scalar (tensor-before-scalar ordering required)")
        self._specs.append(spec)
        self._data[spec.name] = spec.value

    def _add_scalar(self, spec: Scalar) -> None:
        self._reject_bad_name(spec.name)
        self._has_scalar = True
        self._specs.append(spec)
        self._data[spec.name] = spec.value

    def _reject_bad_name(self, name: str) -> None:
        # A name already stored duplicates an argument. A name that resolves to a
        # real attribute (the `specs`/`clone`/`tensor_names`/`add_*` members)
        # would shadow that member: `__getattr__` only fires on lookup miss, so
        # `args.<name>` would return the member, not the argument value. Reject
        # both — names must be unique across tensors and scalars and must not
        # collide with the container's own surface.
        if name in self._data:
            raise ValueError(f"TaskArgsBuilder: duplicate argument name {name!r}")
        if hasattr(self, name):
            raise ValueError(f"TaskArgsBuilder: argument name {name!r} conflicts with builder attributes/methods")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(f"TaskArgsBuilder has no argument '{name}'") from None

    def clone(self) -> TaskArgsBuilder:
        """Deep clone: all tensors are cloned, scalars copied."""
        import torch  # noqa: PLC0415

        new = TaskArgsBuilder.__new__(TaskArgsBuilder)
        new._specs = []
        new._data = {}
        new._has_scalar = False
        for spec in self._specs:
            if isinstance(spec, TensorArg):
                cloned = spec.value.clone() if isinstance(spec.value, torch.Tensor) else spec.value
                new_spec = spec._replace(value=cloned)
                new._specs.append(new_spec)
                new._data[spec.name] = cloned
            elif isinstance(spec, Scalar):
                import copy  # noqa: PLC0415

                new._has_scalar = True
                cloned_val = copy.copy(spec.value)
                new_spec = Scalar(spec.name, cloned_val)
                new._specs.append(new_spec)
                new._data[spec.name] = cloned_val
        return new

    @property
    def specs(self) -> list:
        """Ordered list of TensorArg/Scalar specs."""
        return self._specs

    def tensor_names(self) -> list[str]:
        """Names of all tensor arguments, in order."""
        return [s.name for s in self._specs if isinstance(s, TensorArg)]


class _RehostedTaskArgs:
    """Move a builder's host tensors into born-shared child buffers.

    ``Worker.init()`` is eager: the L3 chip/sub children are forked in ``init()``,
    before ``generate_args()`` runs, so a plain post-init host tensor's raw VA is
    not in any child's address space. Each host tensor is rehosted into its own
    ``create_buffer`` (a POSIX shm a child maps by canonical identity) with
    dtype / shape / value preserved, and the builder is rebound to a view over
    that buffer so multi-round reset, dispatch, and golden compare all read and
    write the same physical pages the children see.

    Each tensor gets an independent buffer (no aliasing of one registered range).
    A non-contiguous / non-faithfully-representable layout is rejected rather
    than silently copied to contiguous. ``release()`` frees every buffer in LIFO
    order; a partial-construction failure rolls the builder back and frees what
    was already allocated.
    """

    def __init__(self, worker, test_args: TaskArgsBuilder):
        import torch  # noqa: PLC0415

        self._worker = worker
        self._torch = torch
        self._buffers: list = []  # (Buffer, view) in creation order
        self._originals: dict[str, Any] = {}  # name -> pre-rehost tensor
        self._handles: dict[str, Any] = {}  # name -> owning Buffer (for _build_l3_task_args refs)
        self._test_args = test_args
        self._reject_aliased_tensors(test_args)
        try:
            new_specs = []
            for spec in test_args._specs:
                # Only non-empty host tensors carry bytes across the process edge;
                # an empty tensor is never dereferenced by the child, so it is
                # left untouched rather than allocating a zero-length buffer.
                if isinstance(spec, TensorArg) and isinstance(spec.value, torch.Tensor) and spec.value.numel() > 0:
                    handle, view = self._rehost_one(spec.value)
                    self._originals[spec.name] = test_args._data[spec.name]
                    self._handles[spec.name] = handle
                    test_args._data[spec.name] = view
                    new_specs.append(spec._replace(value=view))
                else:
                    new_specs.append(spec)
            test_args._specs = new_specs
            # Expose the owning handles so the L3 arg builder can name each rehosted tensor as a
            # TensorArg (handle.ref); the L2 chip builder keeps using the raw views.
            test_args._rehost_handles = self._handles
        except BaseException:
            self.release()
            raise

    def _reject_aliased_tensors(self, test_args: TaskArgsBuilder) -> None:
        # Two args whose storage byte-ranges overlap encode an OverlapMap
        # dependency that independent born-shared buffers cannot preserve, so
        # reject rather than silently split them into separate storage.
        torch = self._torch
        ranges: list = []  # (name, lo, hi)
        for spec in test_args._specs:
            if not (isinstance(spec, TensorArg) and isinstance(spec.value, torch.Tensor)):
                continue
            t = spec.value
            if t.numel() == 0:
                continue
            lo = t.data_ptr()
            hi = lo + t.numel() * t.element_size()
            for oname, olo, ohi in ranges:
                if lo < ohi and olo < hi:
                    raise ValueError(
                        f"SceneTest rehost: tensors {spec.name!r} and {oname!r} alias overlapping storage; "
                        "an aliased layout is not faithfully representable across the process edge — build "
                        "them as independent tensors in generate_args()"
                    )
            ranges.append((spec.name, lo, hi))

    def _rehost_one(self, t):
        torch = self._torch
        if t.device.type != "cpu":
            raise ValueError(
                f"SceneTest rehost: a host tensor crossing a process edge must be a CPU tensor, got "
                f"device {t.device}; a device tensor must be declared child_memory, not rehosted to host"
            )
        if not t.is_contiguous():
            raise ValueError(
                "SceneTest rehost: a host tensor crossing a process edge must be contiguous to move "
                "into a born-shared child buffer; a non-contiguous / aliased layout is not faithfully "
                "representable — build it contiguous in generate_args()"
            )
        nbytes = t.numel() * t.element_size()
        handle = self._worker.create_buffer(nbytes)
        try:
            shm = handle.shm
            assert shm is not None
            view = torch.frombuffer(shm.buf, dtype=t.dtype, count=t.numel()).view(t.shape)
            view.copy_(t)
        except BaseException:
            handle.close()
            raise
        self._buffers.append((handle, view))
        return handle, view

    def release(self) -> None:
        # Restore the builder's original entries (dropping the born-shared view
        # refs), then free each buffer in LIFO order after releasing its view.
        for name, orig in self._originals.items():
            self._test_args._data[name] = orig
        self._test_args._specs = [
            s._replace(value=self._originals[s.name]) if isinstance(s, TensorArg) and s.name in self._originals else s
            for s in self._test_args._specs
        ]
        self._originals.clear()
        self._handles.clear()
        if hasattr(self._test_args, "_rehost_handles"):
            self._test_args._rehost_handles = {}
        while self._buffers:
            handle, view = self._buffers.pop()
            del view
            try:
                handle.close()  # drops the view above, then closes + unlinks the POSIX shm
            except Exception as exc:  # noqa: BLE001 -- best-effort cleanup; a leak here must not mask the test result, but process-control exceptions still propagate
                logger.warning("SceneTest rehost cleanup: handle.close failed: %s", exc)


class ChildMemoryTaskArgs:
    """Own a case's device buffers until release; upload each input exactly once.

    The device-side counterpart of :class:`_RehostedTaskArgs`: that one relocates a
    builder's host tensors into born-shared child buffers so a forked child can
    reach them, this one relocates them onto the device so every round reuses one
    address instead of re-copying it in every round.

    ``add`` consumes one CPU contiguous fixture at a time, so a streaming driver
    can discard each large weight before materializing its successor. Callers
    retain ordinary host outputs separately when they need copy-back.
    """

    def __init__(self, worker):
        self.worker = worker
        self.buffers = {}
        self.tensors = {}
        self.directions = {}

    @cached_property
    def _memory(self):
        from simpler.device_memory import FixedDeviceMemory  # noqa: PLC0415

        memory = self.worker.device_memory()
        if isinstance(memory, FixedDeviceMemory):
            raise NotImplementedError("child_memory requires dynamically allocated device memory")
        return memory

    def add(self, name, host, direction):
        from simpler.task_interface import ArgDirection as D  # noqa: PLC0415

        from simpler_setup.torch_interop import torch_dtype_to_datatype  # noqa: PLC0415

        if name in self.directions:
            raise ValueError(f"Duplicate child-memory tensor {name!r}")
        if direction not in (D.IN, D.OUT, D.INOUT):
            raise ValueError(f"Child-memory tensor {name!r} has an unsupported direction")
        if host.device.type != "cpu" or not host.is_contiguous():
            raise ValueError(f"Child-memory tensor {name!r} must be a contiguous CPU tensor")
        size = host.numel() * host.element_size()
        if not size:
            # An empty tensor names no device bytes. Leaving it unrecorded keeps
            # it on the ordinary host-memory path, so `build_args` callers must
            # reconcile their own argument list -- see the count check there.
            return
        buf = self._memory.malloc(size)
        try:
            if direction != D.OUT:
                self.worker.copy_to(buf, host)
            tensor = buf.tensor(tuple(host.shape), int(torch_dtype_to_datatype(host.dtype).value))
        except BaseException:
            try:
                self._memory.free(buf)
            except Exception as exc:  # noqa: BLE001 -- preserve the construction failure
                logger.warning("Child-memory tensor cleanup failed: %s", exc)
            raise
        self.buffers[name] = buf
        self.tensors[name] = tensor
        self.directions[name] = direction

    def build_args(self, expected_count=None):
        """Build all-child-memory L2 args, preserving direction.

        ``expected_count`` is the caller's tensor-argument count. A mismatch means
        `add` skipped an empty tensor, so every later argument would shift against
        the orchestration signature -- reject that rather than dispatch a silently
        misaligned argument list.
        """
        from simpler.task_interface import ArgDirection as D  # noqa: PLC0415
        from simpler.task_interface import TaskArgs, TensorArgType  # noqa: PLC0415

        if expected_count is not None and expected_count != len(self.tensors):
            raise ValueError(
                f"build_args expected {expected_count} child-memory tensors but holds {len(self.tensors)}; "
                "an empty tensor cannot be child memory -- keep it on the host-memory path instead."
            )
        tags = {D.IN: TensorArgType.INPUT, D.OUT: TensorArgType.OUTPUT_EXISTING, D.INOUT: TensorArgType.INOUT}
        args = TaskArgs()
        for name, tensor in self.tensors.items():
            args.add_tensor(tensor, tags[self.directions[name]])
        return args

    def copy_back(self, test_args, names):
        for name in names:
            if name in self.buffers:
                self.worker.copy_from(getattr(test_args, name), self.buffers[name])

    def release(self):
        """Release in LIFO order, even when an individual free fails."""
        self.tensors.clear()
        self.directions.clear()
        while self.buffers:
            _, buf = self.buffers.popitem()
            try:
                self._memory.free(buf)
            except Exception as exc:  # noqa: BLE001 -- attempt all frees, preserve the test result
                logger.warning("Child-memory tensor cleanup failed: %s", exc)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.release()


# ---------------------------------------------------------------------------
# CallableNamespace — dot-access container for L3 callables
# ---------------------------------------------------------------------------


class CallableNamespace:
    """Dot-access container for compiled/prepared callables.

    Used by L3 orch functions to access callables by name::

        callables.vector_kernel       # → ChipCallable object
        callables.vector_kernel_sig   # → signature list
        callables.verify              # → CallableHandle

    Also provides ``keep()`` for lifetime management: L3 orch functions
    that build transient Python objects (e.g. a ``TaskArgs``) whose
    raw pointers are submitted to the C++ scheduler must register them
    via ``keep()`` so they outlive the scheduler drain::

        def run_dag(w, callables, task_args, config):
            chip_args = TaskArgs()
            chip_args.add_tensor(_rehosted_ref(task_args, "a"), TensorArgType.INPUT)
            callables.keep(chip_args)  # survive until drain finishes
            ...
    """

    def __init__(self, entries: dict):
        self._entries = dict(entries)
        self._keepalive: list = []

    def __getattr__(self, name: str):
        try:
            return self._entries[name]
        except KeyError:
            raise AttributeError(f"CallableNamespace has no entry '{name}'") from None

    def keep(self, *objs):
        """Register objects to keep alive until this namespace is destroyed."""
        if not objs:
            return None
        self._keepalive.extend(objs)
        return objs[0] if len(objs) == 1 else objs


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _child_memory_args(worker, test_args, signature):
    """Own the device buffers for every `child_memory` TensorArg, for the whole case.

    Returns an owner whose `tensors` is empty when nothing is declared, so the
    caller's arg build falls through to ordinary host memory. Child-memory storage
    may not alias any other argument's storage: independent device buffers
    cannot preserve an overlap the orchestrator would otherwise see.
    """
    specs = [spec for spec in test_args.specs if isinstance(spec, TensorArg)]
    if not any(spec.child_memory for spec in specs):
        return ChildMemoryTaskArgs(worker)
    if len(specs) != len(signature):
        raise ValueError("TensorArg count must match the orchestration signature")
    ranges = []
    for spec in specs:
        host = spec.value
        if host.numel():
            # Unselected tensors may be strided: their full span participates
            # in overlap rejection when either argument is child memory.
            span = 1 + sum((n - 1) * stride for n, stride in zip(host.shape, host.stride()))
            lo = host.data_ptr()
            hi = lo + span * host.element_size()
            for other, start, end in ranges:
                if (spec.child_memory or other.child_memory) and lo < end and start < hi:
                    raise ValueError(f"Child-memory tensors cannot alias: {spec.name!r}, {other.name!r}")
            ranges.append((spec, lo, hi))
    child_args = ChildMemoryTaskArgs(worker)
    try:
        for spec, direction in zip(specs, signature):
            if spec.child_memory:
                child_args.add(spec.name, spec.value, direction)
    except BaseException:
        child_args.release()
        raise
    return child_args


def _build_l2_ref_args(test_args: TaskArgsBuilder, orch_signature: list, worker, child_args=None):
    """Build TensorArg `TaskArgs` from `TaskArgsBuilder` for the L2 `Worker.run` path.

    An L2 leaf consumes its own args: `Worker.run(handle, args, cfg)` materializes each TensorArg to a
    local base in-process. Each tensor is named via ``worker.make_tensor_arg`` (a host tensor;
    at L2 there is no fork, so any host tensor resolves in-process); the direction tag is inert at L2
    but set for parity with the L3 path.

    Explicit `child_memory` arguments use case-owned device addresses; the rest
    keep the per-round host-memory path.

    Returns:
        args: TaskArgs (TensorArg)
        output_names: list of tensor names that are OUTPUT or INOUT
    """
    from simpler.task_interface import ArgDirection, TaskArgs, TensorArgType  # noqa: PLC0415

    from simpler_setup.torch_interop import make_tensor_arg  # noqa: PLC0415

    dir2tag = {
        ArgDirection.IN: TensorArgType.INPUT,
        ArgDirection.OUT: TensorArgType.OUTPUT_EXISTING,
        ArgDirection.INOUT: TensorArgType.INOUT,
    }
    args = TaskArgs()
    output_names: list[str] = []
    tensor_idx = 0
    for spec in test_args.specs:
        if isinstance(spec, TensorArg):
            if tensor_idx >= len(orch_signature):
                raise ValueError(
                    f"TensorArg '{spec.name}' at index {tensor_idx} has no matching entry in "
                    f"orchestration signature (length {len(orch_signature)}). "
                    f"Update CALLABLE['orchestration']['signature'] to match generate_args()."
                )
            direction = orch_signature[tensor_idx]
            if child_args is not None and spec.name in child_args.tensors:
                tensor_arg = child_args.tensors[spec.name]
            else:
                tensor_arg = make_tensor_arg(worker, spec.value)
            args.add_tensor(tensor_arg, dir2tag.get(direction, TensorArgType.INPUT), transfer=spec.transfer)
            if direction in (ArgDirection.OUT, ArgDirection.INOUT):
                output_names.append(spec.name)
            tensor_idx += 1
        elif isinstance(spec, Scalar):
            args.add_scalar(spec.value)

    return args, output_names


def _build_chip_task_args(test_args: TaskArgsBuilder, orch_signature: list):
    """Build `ChipStorageTaskArgs` (POD) from `TaskArgsBuilder`.

    Used by the direct chip API (`ChipWorker._run_slot(slot, chip_args, config)`, e.g. the
    prepared-callable tests): the chip worker expects the runtime.so ABI-shaped POD directly (no tags).
    The `Worker.run` L2 path instead builds TensorArg args via `_build_l2_ref_args`.

    Returns:
        chip_args: ChipStorageTaskArgs (POD)
        output_names: list of tensor names that are OUTPUT or INOUT
    """
    from simpler.task_interface import (  # noqa: PLC0415
        ArgDirection,
        ChipStorageTaskArgs,
    )

    # make_chip_tensor_arg builds the chip POD (ChipTensor, carries an address) for the direct
    # ChipWorker path — distinct from Worker.make_tensor_arg, which names a wire TensorArg.
    from simpler_setup.torch_interop import make_chip_tensor_arg  # noqa: PLC0415

    chip_args = ChipStorageTaskArgs()
    output_names: list[str] = []

    tensor_idx = 0
    for spec in test_args.specs:
        if isinstance(spec, TensorArg):
            if tensor_idx >= len(orch_signature):
                raise ValueError(
                    f"TensorArg '{spec.name}' at index {tensor_idx} has no matching entry in "
                    f"orchestration signature (length {len(orch_signature)}). "
                    f"Update CALLABLE['orchestration']['signature'] to match generate_args()."
                )
            direction = orch_signature[tensor_idx]
            chip_args.add_tensor(make_chip_tensor_arg(spec.value), transfer=spec.transfer)
            if direction in (ArgDirection.OUT, ArgDirection.INOUT):
                output_names.append(spec.name)
            tensor_idx += 1
        elif isinstance(spec, Scalar):
            chip_args.add_scalar(spec.value)

    return chip_args, output_names


def _rehosted_buffer_for(test_args: TaskArgsBuilder, tensor):
    """The rehosted ``tensor``'s owning Buffer, matched by its backing address."""
    base = int(tensor.data_ptr())
    for handle in getattr(test_args, "_rehost_handles", {}).values():
        if handle.base == base:
            return handle
    raise ValueError("tensor is not a rehosted arg (no create_buffer handle with a matching base)")


def _rehosted_ref_for(test_args: TaskArgsBuilder, tensor):
    """A ``TensorArg`` over the rehosted ``tensor``'s owning handle, matched by its backing address.

    Like ``_rehosted_ref`` but keyed by the (rehosted) tensor object a hand-written orch already holds,
    rather than its name — the rehosted view's ``data_ptr`` is its create_buffer handle's base.
    """
    from simpler_setup.torch_interop import torch_dtype_to_datatype  # noqa: PLC0415

    handle = _rehosted_buffer_for(test_args, tensor)
    return handle.tensor(shapes=tuple(tensor.shape), dtype=torch_dtype_to_datatype(tensor.dtype).value)


def _l3_ref(test_args: TaskArgsBuilder, name: str, worker=None):
    """A ``TensorArg`` naming the L3 tensor arg ``name``.

    Two ways a scene test's host tensor becomes child-visible: the framework rehosts it into a
    create_buffer (POSIX shm) — use that handle; or a test pre-allocates a ``share_memory_()`` tensor
    before ``init()`` (fork-inherited MAP_SHARED) — name it via ``worker.make_tensor_arg`` (FORK_SHM).
    """
    from simpler_setup.torch_interop import torch_dtype_to_datatype  # noqa: PLC0415

    t = getattr(test_args, name)
    dtype = torch_dtype_to_datatype(t.dtype).value
    handle = getattr(test_args, "_rehost_handles", {}).get(name)
    if handle is not None:
        return handle.tensor(shapes=tuple(t.shape), dtype=dtype)
    if worker is not None:
        return worker.make_tensor_arg(t, shapes=tuple(t.shape), dtype=dtype)
    raise ValueError(
        f"L3 tensor arg '{name}' has no rehosted handle; rehost the args or pass worker= "
        f"so it can be named via Worker.make_tensor_arg"
    )


def _rehosted_ref(test_args: TaskArgsBuilder, name: str):
    """A ``TensorArg`` over the rehosted tensor ``name`` (framework rehost only). For a hand-written
    L3 orch naming one rehosted tensor as a task arg (e.g. the chip output as a sub-task INPUT)."""
    return _l3_ref(test_args, name, worker=None)


def _build_l3_task_args(test_args: TaskArgsBuilder, orch_signature: list, worker=None):
    """Build a tagged `TaskArgs` (Tensors) from a `TaskArgsBuilder` for the L3 path
    (`orch.submit_next_level`); the tags drive dependency inference.

    Names each tensor as a TensorArg over its framework-rehosted create_buffer handle, or — for a test
    that pre-allocates ``share_memory_()`` tensors before ``init()`` — via ``worker.make_tensor_arg`` when
    ``worker`` is passed.

    Returns:
        chip_args: TaskArgs (tagged)
        output_names: list of tensor names that are OUTPUT or INOUT
    """
    from simpler.task_interface import (  # noqa: PLC0415
        ArgDirection,
        TaskArgs,
        TensorArgType,
    )

    _DIR_TO_TAG = {
        ArgDirection.IN: TensorArgType.INPUT,
        ArgDirection.OUT: TensorArgType.OUTPUT_EXISTING,
        ArgDirection.INOUT: TensorArgType.INOUT,
    }

    # Each rehosted tensor is named as a TensorArg over its owning create_buffer handle (the child
    # maps it by canonical identity); tags drive dependency inference.
    chip_args = TaskArgs()
    output_names: list[str] = []

    tensor_idx = 0
    for spec in test_args.specs:
        if isinstance(spec, TensorArg):
            if tensor_idx >= len(orch_signature):
                raise ValueError(
                    f"TensorArg '{spec.name}' at index {tensor_idx} has no matching entry in "
                    f"orchestration signature (length {len(orch_signature)}). "
                    f"Update CALLABLE['orchestration']['signature'] to match generate_args()."
                )
            direction = orch_signature[tensor_idx]
            tag = _DIR_TO_TAG.get(direction, TensorArgType.INPUT)
            chip_args.add_tensor(_l3_ref(test_args, spec.name, worker), tag, transfer=spec.transfer)
            if direction in (ArgDirection.OUT, ArgDirection.INOUT):
                output_names.append(spec.name)
            tensor_idx += 1
        elif isinstance(spec, Scalar):
            chip_args.add_scalar(spec.value)

    return chip_args, output_names


_env_guard = threading.Lock()
_active_env_scopes = 0
_env_override_active = False


@contextmanager
def _temporary_env(env_updates):
    """Allow concurrent unmodified scopes, and require exclusive access for overrides."""
    global _active_env_scopes, _env_override_active
    with _env_guard:
        if _env_override_active or (env_updates and _active_env_scopes):
            raise RuntimeError("scene RUNTIME_ENV overrides require exclusive in-process execution")
        _active_env_scopes += 1
        _env_override_active = bool(env_updates)
    old = {}
    try:
        for key, value in env_updates.items():
            previous = os.environ.get(key)
            os.environ[key] = value
            old[key] = previous
        yield
    finally:
        try:
            for key, previous in old.items():
                if previous is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = previous
        finally:
            with _env_guard:
                _active_env_scopes -= 1
                _env_override_active = False


def _resolve_callable_paths(cls, cls_dir):
    """Resolve relative source paths in CALLABLE against cls_dir."""
    callable_spec = cls.CALLABLE
    if "callables" in callable_spec:
        # L3: resolve inside each ChipCallable entry
        resolved = []
        for entry in callable_spec["callables"]:
            if "orchestration" in entry:
                entry = dict(entry)
                _resolve_chip_entry_paths(entry, cls_dir)
            resolved.append(entry)
        callable_spec["callables"] = resolved
    else:
        # L2: resolve orchestration + incores directly
        _resolve_chip_entry_paths(callable_spec, cls_dir)


def _resolve_chip_entry_paths(entry, cls_dir):
    """Resolve relative source paths in a chip entry (orchestration + incores)."""
    if "orchestration" in entry:
        orch = entry["orchestration"]
        if isinstance(orch, dict) and "source" in orch and not os.path.isabs(orch["source"]):
            entry["orchestration"] = dict(orch)
            entry["orchestration"]["source"] = str(cls_dir / orch["source"])
    if "incores" in entry:
        resolved = []
        for k in entry["incores"]:
            k = dict(k)
            if "source" in k and not os.path.isabs(k["source"]):
                k["source"] = str(cls_dir / k["source"])
            if k.get("extra_include_dirs"):
                k["extra_include_dirs"] = [
                    d if "$" in str(d) or os.path.isabs(str(d)) else str((cls_dir / str(d)).resolve())
                    for d in k["extra_include_dirs"]
                ]
            resolved.append(k)
        entry["incores"] = resolved


def _resolve_incore_include_dirs(dirs, incore):
    """Resolve an incore's ``extra_include_dirs`` down to usable ``-I`` paths.

    Entries may use ``$VAR`` (typically ``$ASCEND_HOME_PATH``, so a CANN-linked
    kernel does not hardcode a machine-specific path); relative ones were made
    absolute against the test file's directory when the class was declared.

    This runs when the kernel is compiled, not when its module is imported —
    a case declaring a CANN dependency is still collected on sim and macOS
    runners that have no CANN at all, and must not fail there.

    A vendored toolkit ships one over-broad candidate list across SDK versions,
    so paths that do not exist here are dropped. An unset variable raises, and so
    does a declared set where nothing survived: that means the SDK is absent, and
    saying so beats a "file not found" from deep inside vendored code.
    """
    name = incore.get("name", incore.get("source", "?"))
    resolved = []
    for raw in dirs:
        expanded = os.path.expandvars(str(raw))
        if "$" in expanded:
            raise ValueError(
                f"incore {name}: extra_include_dirs entry {raw!r} references an environment "
                f"variable that is not set. Export it (e.g. ASCEND_HOME_PATH for CANN headers) "
                f"before running."
            )
        if Path(expanded).is_dir():
            resolved.append(expanded)
    if not resolved:
        raise ValueError(
            f"incore {name}: none of its {len(dirs)} extra_include_dirs exist on this machine, "
            f"so the SDK they come from is not installed where the test expects. Tried:\n  "
            + "\n  ".join(os.path.expandvars(str(d)) for d in dirs)
        )
    return resolved


def _extract_name_map(callable_spec: dict) -> dict:
    """Extract name mapping from a CALLABLE spec.

    Each level exports only its own ``callable_id_to_name`` — the mapping
    from next-level-down IDs to human-readable names.  No cross-level
    nesting: the perf data declares its level, the mapping declares its
    level, and the tool matches them.

    * **L2** — ``callable_id`` = incore ``func_id``::

        {"level": 2, "orchestrator_name": "PagedAttn",
         "callable_id_to_name": {"0": "QK", "1": "SF"}}

    * **L3** — ``callable_id`` = index in ``callables`` list::

        {"level": 3, "orchestrator_name": "run_dag",
         "callable_id_to_name": {"0": "vec_kernel", "1": "verify"}}
    """
    if "callables" not in callable_spec:
        # L2: orchestration + incores
        callable_id_to_name: dict[str, str] = {}
        orch = callable_spec.get("orchestration", {})
        orchestrator_name = orch.get("name") if isinstance(orch, dict) else None
        for k in callable_spec.get("incores", []):
            if "name" in k and "func_id" in k:
                callable_id_to_name[str(k["func_id"])] = k["name"]
        result: dict = {"level": 2, "orchestrator_name": orchestrator_name}
        if callable_id_to_name:
            result["callable_id_to_name"] = callable_id_to_name
        return result

    # L3: Python orch function + callables list
    orch = callable_spec.get("orchestration")
    orchestrator_name = getattr(orch, "__name__", None) if callable(orch) else None

    callable_id_to_name = {}
    for idx, entry in enumerate(callable_spec["callables"]):
        callable_id_to_name[str(idx)] = entry.get("name", f"callable_{idx}")

    result = {"level": 3, "orchestrator_name": orchestrator_name}
    if callable_id_to_name:
        result["callable_id_to_name"] = callable_id_to_name
    return result


def _dump_name_map(mapping: dict, output_path: Path) -> Path | None:
    """Write name mapping to JSON if it contains any names. Returns path or None."""
    import json as _json  # noqa: PLC0415

    if not mapping.get("callable_id_to_name") and not mapping.get("orchestrator_name"):
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        _json.dump(mapping, f, indent=2)
    return output_path


def _parse_case_selector(value: str) -> tuple[str | None, str | None]:
    """Parse one ``--case`` value into ``(class_name, case_name)``.

    ``Foo`` -> ``(None, "Foo")`` (any class)
    ``ClassA::Foo`` -> ``("ClassA", "Foo")``
    ``ClassA::`` -> ``("ClassA", None)`` (all cases in ClassA)
    ``::Foo`` -> ``(None, "Foo")``
    """
    if "::" in value:
        cls_part, case_part = value.split("::", 1)
        return (cls_part or None, case_part or None)
    return (None, value)


def _match_selectors(cls_name: str, case_name: str, selectors: list[tuple]) -> bool:
    """True if ``(cls_name, case_name)`` matches any selector (empty list means no selector filter)."""
    if not selectors:
        return True
    for sel_cls, sel_case in selectors:
        if (sel_cls is None or sel_cls == cls_name) and (sel_case is None or sel_case == case_name):
            return True
    return False


def is_manual_for_platform(manual, platform: str | None) -> bool:
    """Whether a case's manual value applies to the selected platform.

    ``True`` keeps the original all-platform behavior. A platform name or a
    collection of platform names moves only those executions to the manual
    sweep while leaving the same case in Per-PR coverage elsewhere.
    """
    if isinstance(manual, str):
        return manual == platform
    if isinstance(manual, (list, tuple, set, frozenset)):
        return platform in manual
    return bool(manual)


def manual_marker_applies(marker, platform: str | None) -> bool:
    if marker is None:
        return False

    import pytest  # noqa: PLC0415

    unknown_kwargs = set(marker.kwargs) - {"platforms"}
    if unknown_kwargs:
        names = ", ".join(sorted(unknown_kwargs))
        raise pytest.UsageError(f"@pytest.mark.manual got unsupported keyword argument(s): {names}")
    if marker.args and "platforms" in marker.kwargs:
        raise pytest.UsageError(
            "@pytest.mark.manual platforms must be passed either positionally or by keyword, not both"
        )

    if "platforms" in marker.kwargs:
        platforms = marker.kwargs["platforms"]
    elif marker.args:
        platforms = marker.args[0] if len(marker.args) == 1 else marker.args
    else:
        return True
    if platforms is None or platform is None:
        return True
    return is_manual_for_platform(platforms, platform)


def is_manual_item(item, platform):
    return any(manual_marker_applies(marker, platform) for marker in item.iter_markers("manual"))


def is_manual_scene_case(item, case, platform):
    """A pytest method or parameter may move all its matching scene cases to Daily."""
    return is_manual_for_platform(case.get("manual"), platform) or is_manual_item(item, platform)


def _select_cases(test_classes, platform: str, selectors: list[tuple], manual_mode: str):
    """Resolve (class, case) pairs to run. Validates selectors strictly.

    Filters: platform match -> selector match -> manual_mode (exclude/include/only).
    Raises ``ValueError`` on unknown selector class/case or empty selection.
    """
    class_index = {c.__name__: c for c in test_classes}
    for sel_cls, _ in selectors:
        if sel_cls is not None and sel_cls not in class_index:
            available = ", ".join(sorted(class_index)) or "(none)"
            raise ValueError(f"--case: unknown class '{sel_cls}'. Available: {available}")
    for sel_cls, sel_case in selectors:
        if sel_case is None:
            continue
        scoped = [class_index[sel_cls]] if sel_cls else test_classes
        if not any(case["name"] == sel_case for c in scoped for case in c.CASES):
            scope = sel_cls or "any class"
            raise ValueError(f"--case: case '{sel_case}' not found in {scope}")

    selected: list[tuple] = []
    for cls in test_classes:
        for case in cls.CASES:
            if platform not in case["platforms"]:
                continue
            if not _match_selectors(cls.__name__, case["name"], selectors):
                continue
            is_manual = is_manual_for_platform(case.get("manual"), platform)
            if manual_mode == "exclude" and is_manual:
                continue
            if manual_mode == "only" and not is_manual:
                continue
            selected.append((cls, case))

    if not selected:
        if selectors:
            sel_str = ", ".join(f"{c or '*'}::{n or '*'}" for c, n in selectors)
            hint = " (matches are manual; pass --manual include or only)" if manual_mode == "exclude" else ""
            raise ValueError(f"--case: no cases matched [{sel_str}] for platform={platform}{hint}")
        raise ValueError(f"No cases matched platform={platform} (manual={manual_mode})")
    return selected


def _discover_module_test_classes(module):
    """Return scene-test classes defined by ``module``, excluding imported helpers."""
    return [
        value
        for value in vars(module).values()
        if isinstance(value, type)
        and issubclass(value, SceneTestCase)
        and value is not SceneTestCase
        and value.__module__ == module.__name__
        and hasattr(value, "CASES")
    ]


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _outputs_dir() -> Path:
    """Root directory under which per-case output prefixes are created."""
    return _project_root() / "outputs"


def build_output_prefix(case_label: str) -> Path:
    """Per-case directory for diagnostic artifacts.

    Each case gets its own ``outputs/<case_label>_<timestamp>/`` directory; the
    runtime writes ``chip_swimlane_records.json``, ``args_dump/``, and ``pmu.csv``
    under that root with fixed filenames. Two cases of the same name run in
    the same second is not a contemplated scenario (parallel xdist runs differ
    by class+method).

    The directory is created here: the dep_gen host replay (and any other
    writer) ``fopen``s ``<prefix>/<file>`` directly without an mkdir of its
    own, so the prefix must exist before the runtime call.
    """
    from datetime import datetime  # noqa: PLC0415

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_label = _sanitize_for_filename(case_label)
    prefix = _outputs_dir() / f"{safe_label}_{timestamp}"
    prefix.mkdir(parents=True, exist_ok=True)
    return prefix


def _run_swimlane_converter(
    input_path: Path | None = None,
    func_names_path: Path | None = None,
    enable_overhead: bool = False,
    host_logs: list[Path] | None = None,
    *,
    dispatch: str | None = None,
    dispatch_id: str | None = None,
    output_path: Path | None = None,
    publish_derived_host_logs: bool = False,
) -> bool:
    """Invoke the bundled swimlane converter as a subprocess.

    Returns whether it produced its output, so a caller with a narrower fallback
    than "give up" can take it.

    When ``input_path`` is given, the converter derives its output filename from
    the input's timestamp (see ``swimlane_converter._resolve_output_path``).
    Without it, the converter auto-selects the latest ``chip_swimlane_records_*.json``.

    ``enable_overhead`` forwards the converter's ``--overhead`` flag — adds the
    8 Overhead Analysis counter tracks (per-engine idle/ready/overhead + system
    all/has overhead) under the AICPU Scheduler process. Needs deps.json; the
    converter silently no-ops if deps is absent.
    """
    import logging  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    logger = logging.getLogger(__name__)
    cmd = [sys.executable, "-m", "simpler_setup.tools.swimlane_converter"]
    if input_path is not None:
        cmd.append(str(input_path))
    if func_names_path is not None:
        cmd += ["--func-names", str(func_names_path)]
    if dispatch is not None:
        cmd += ["--dispatch", dispatch]
    if dispatch_id is not None:
        cmd += ["--dispatch-id", dispatch_id]
    if output_path is not None:
        cmd += ["--output", str(output_path)]
    for host_log in host_logs or []:
        cmd += ["--host-log", str(host_log)]
    if publish_derived_host_logs:
        cmd.append("--publish-derived-host-logs")
    if enable_overhead:
        cmd.append("--overhead")
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        if result.stdout:
            logger.info(result.stdout)
        if result.stderr:
            logger.warning(result.stderr.strip())
        logger.info("Swimlane JSON generation completed")
        return True
    except subprocess.CalledProcessError as e:
        logger.warning(f"Failed to generate swimlane JSON: {e}")
        if e.stdout:
            logger.debug(f"stdout: {e.stdout}")
        if e.stderr:
            logger.warning(f"stderr: {e.stderr.strip()}")
        return False


def _bound_host_logs() -> list[Path]:
    """Flush and locate the live process-session logs without copying."""
    try:
        from _task_interface import _host_log_directory  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
    except ImportError:
        return []
    bound = _host_log_directory()
    if not bound:
        return []
    from simpler.task_interface import _flush_host_log_or_warn  # noqa: PLC0415

    if not _flush_host_log_or_warn("SceneTest Host log conversion"):
        return []
    return sorted(Path(bound).glob("host.*.log"))


def _sanitize_for_filename(s: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in s)


def _rank_dirs(output_prefix: Path) -> list[Path]:
    """Return the ``rankN`` roots below a case prefix, ordered by Rank."""
    return sorted(
        (path for path in output_prefix.glob("rank*") if path.is_dir() and path.name.removeprefix("rank").isdigit()),
        key=lambda path: int(path.name.removeprefix("rank")),
    )


def _rank_capture_dirs(output_prefix: Path) -> list[Path]:
    """Return deterministic ``rankN/dN`` capture roots below a case prefix."""
    captures = []
    for rank_dir in _rank_dirs(output_prefix):
        captures.extend(
            sorted(
                (path for path in rank_dir.glob("d*") if path.is_dir() and path.name.removeprefix("d").isdigit()),
                key=lambda path: int(path.name.removeprefix("d")),
            )
        )
    return captures


def _convert_rank_swimlanes(
    case_label: str,
    output_prefix: Path,
    *,
    callable_spec: dict | None,
    enable_overhead: bool,
    logger: logging.Logger,
    host_logs: list[Path] | None = None,
) -> None:
    """Convert the ``rankN/dN`` captures below one L3 case prefix.

    Cross-Rank merging puts every Rank on a common Host timeline by placing each
    one inside the ``chip.run.runner_run`` window that contained it, so it needs
    the run's Host log rather than a particular capture level.

    A merge the converter cannot make — no Host log under the prefix, or
    captures that pair ambiguously with the invocations in it — still leaves
    every Rank's own capture readable, so each is then converted on its own
    relative timeline. Losing the common axis should cost the common axis, not
    the whole case's swimlane.
    """
    from simpler_setup.tools.swimlane_converter import (  # noqa: PLC0415, PLC2701
        _capture_records_paths,
        discover_l3_conversion_targets,
    )

    def dump_name_map(capture_dir: Path) -> Path | None:
        if not callable_spec:
            return None
        safe_label = _sanitize_for_filename(case_label)
        return _dump_name_map(_extract_name_map(callable_spec), capture_dir / f"name_map_{safe_label}.json")

    # Both shapes count: the fixed name the non-retained path writes, and a
    # retained artifact the capture's own dispatch identity names.
    captures = [path for path in _rank_capture_dirs(output_prefix) if _capture_records_paths(path)]
    if not captures:
        logger.warning(f"[{case_label}] no Rank capture is present under {output_prefix}")
        return

    try:
        targets = discover_l3_conversion_targets(output_prefix)
    except ValueError as error:
        logger.warning(f"[{case_label}] {error}")
        return
    if not targets:
        logger.warning(f"[{case_label}] no complete Rank capture is present under {output_prefix}")
        return

    for target in targets:
        # Directory mode auto-loads each Rank's own sibling name map, so these
        # are dumped in place and never passed as a global override.
        for capture_dir in target["capture_dirs"]:
            dump_name_map(capture_dir)
        merged = _run_swimlane_converter(
            input_path=output_prefix,
            host_logs=host_logs,
            enable_overhead=enable_overhead,
            dispatch=target["dispatch"],
            dispatch_id=target["dispatch_id"],
            output_path=output_prefix / f"{target['output_stem']}.json" if len(targets) > 1 else None,
            publish_derived_host_logs=bool(host_logs),
        )
        if not merged:
            # The files this target selected, never a fresh scan of its
            # directories: a scan would offer the other form too, and could
            # resurrect a capture discovery rejected for a duplicate identity.
            if len(target["capture_dirs"]) != len(target["records_paths"]):
                raise ValueError("swimlane capture directories and record paths must have equal lengths")
            for capture_dir, records_path in zip(target["capture_dirs"], target["records_paths"]):
                _run_swimlane_converter(
                    input_path=records_path,
                    host_logs=host_logs,
                    func_names_path=dump_name_map(capture_dir),
                    enable_overhead=enable_overhead,
                )


def _convert_case_swimlane(
    case_label: str,
    output_prefix: Path,
    callable_spec: dict | None = None,
    enable_overhead: bool = False,
) -> None:
    """Post-case: invoke the swimlane converter on the perf file the runtime
    just wrote into ``<output_prefix>/chip_swimlane_records.json``. No diff/rename
    dance — the path is known a priori from CallConfig.output_prefix.

    A run whose chips are forked ChipWorker children writes below ``rankN/dN``
    instead, and its presence is what selects the multi-Rank postprocessor.
    """
    import logging  # noqa: PLC0415

    logger = logging.getLogger(__name__)
    if _rank_dirs(output_prefix):
        host_logs = _bound_host_logs()
        _convert_rank_swimlanes(
            case_label,
            output_prefix,
            callable_spec=callable_spec,
            enable_overhead=enable_overhead,
            logger=logger,
            host_logs=host_logs,
        )
        return

    perf_file = output_prefix / "chip_swimlane_records.json"
    if not perf_file.exists():
        logger.warning(f"[{case_label}] {perf_file} not produced; skipping conversion")
        return

    # Dump callable name mapping if the CALLABLE spec provides names
    func_names_path = None
    if callable_spec:
        mapping = _extract_name_map(callable_spec)
        safe_label = _sanitize_for_filename(case_label)
        func_names_path = _dump_name_map(mapping, output_prefix / f"name_map_{safe_label}.json")

    _run_swimlane_converter(input_path=perf_file, func_names_path=func_names_path, enable_overhead=enable_overhead)


def _run_deps_viewer(
    input_path: Path,
    func_names_path: Path | None = None,
) -> None:
    """Invoke the bundled deps_viewer tool as a subprocess (text mode).

    Produces ``deps_viewer.txt`` next to ``input_path`` by default.
    """
    import logging  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    logger = logging.getLogger(__name__)
    cmd = [sys.executable, "-m", "simpler_setup.tools.deps_viewer", str(input_path), "--format", "text"]
    if func_names_path is not None:
        cmd += ["--func-names", str(func_names_path)]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        if result.stdout:
            logger.info(result.stdout)
        logger.info("deps_viewer text generation completed")
    except subprocess.CalledProcessError as e:
        logger.warning(f"Failed to generate deps_viewer.txt: {e}")
        if e.stdout:
            logger.debug(f"stdout: {e.stdout}")
        if e.stderr:
            logger.debug(f"stderr: {e.stderr}")


def _graph_case_dep_gen(
    case_label: str,
    output_prefix: Path,
    callable_spec: dict | None = None,
) -> None:
    """Post-case: invoke deps_viewer on the deps.json the dep-gen host
    replay just wrote into ``<output_prefix>/deps.json``.
    """
    import logging  # noqa: PLC0415

    logger = logging.getLogger(__name__)
    deps_file = output_prefix / "deps.json"
    if not deps_file.exists():
        logger.warning(f"[{case_label}] {deps_file} not produced; skipping deps_viewer")
        return

    func_names_path = None
    if callable_spec:
        safe_label = _sanitize_for_filename(case_label)
        name_map_path = output_prefix / f"name_map_{safe_label}.json"
        if name_map_path.exists():
            func_names_path = name_map_path
        else:
            mapping = _extract_name_map(callable_spec)
            func_names_path = _dump_name_map(mapping, name_map_path)

    _run_deps_viewer(input_path=deps_file, func_names_path=func_names_path)


def _plot_case_scope_stats(case_label: str, output_prefix: Path) -> None:
    """Post-case: turn ``<output_prefix>/scope_stats/scope_stats.jsonl`` into
    the self-contained scope_stats HTML report. Path is known a priori from
    CallConfig.output_prefix.
    """
    import logging  # noqa: PLC0415

    logger = logging.getLogger(__name__)
    jsonl_file = output_prefix / "scope_stats" / "scope_stats.jsonl"
    if not jsonl_file.exists():
        logger.warning(f"[{case_label}] {jsonl_file} not produced; skipping scope_stats plot")
        return

    # Imported directly rather than through _runtime_dispatch.get(): scope_stats.jsonl
    # has exactly one possible producer (tmr's ring-based scheduler; hbg has no ring
    # concept for this to measure), so there is no dispatch decision to make here.
    from .tools.tmr import scope_stats_plot  # noqa: PLC0415

    scope_stats_plot.process(jsonl_file)


def finalize_diagnostic_outputs(
    case_label: str,
    output_prefix: str | Path,
    *,
    callable_spec: dict | None = None,
    chip_swimlane: int = 0,
    dep_gen: bool = False,
    scope_stats: bool = False,
    swimlane_overhead: bool = False,
) -> None:
    """Run the postprocessors shared by SceneTest and standalone drivers."""
    prefix = Path(output_prefix)
    rank_capture_dirs = _rank_capture_dirs(prefix)
    if chip_swimlane:
        _convert_case_swimlane(case_label, prefix, callable_spec=callable_spec, enable_overhead=swimlane_overhead)
    if dep_gen:
        dep_targets = [path for path in rank_capture_dirs if (path / "deps.json").is_file()]
        if dep_targets:
            for target in dep_targets:
                _graph_case_dep_gen(case_label, target, callable_spec=callable_spec)
        else:
            _graph_case_dep_gen(case_label, prefix, callable_spec=callable_spec)
    if scope_stats:
        scope_targets = [path for path in rank_capture_dirs if (path / "scope_stats" / "scope_stats.jsonl").is_file()]
        if scope_targets:
            for target in scope_targets:
                _plot_case_scope_stats(case_label, target)
        else:
            _plot_case_scope_stats(case_label, prefix)


def _name_failing_case(exc: BaseException, cls_name: str, case_name: str) -> None:
    """Prefix `exc`'s message with the class and case that raised it, in place.

    The exception object, its type, its traceback and its attributes all survive,
    which two callers depend on:

    - A negative scene test asserts on the exception its own orchestration raised
      (`TestAllreduceIbingNranksError` expects `ValueError`). Re-raising a wrapper
      of a fixed type makes such a test unable to pass however it is written.
    - `conftest._requires_l2_worker_retirement` gates on
      `issubclass(excinfo.type, RuntimeError)` before matching device-poison codes
      in the message. Every code and marker it looks for comes out of the native
      layer as a `RuntimeError`, so preserving the type keeps it classifiable.

    `str(exc)` keeps the original text after the prefix, so both that classifier
    and `pytest.raises(match=...)` still match on it.

    Only `args[0]` is rewritten. An exception that renders itself from dedicated
    attributes rather than from `args` (`OSError` and its errno/strerror) simply
    does not gain the prefix; it is never left inconsistent. Python 3.11's
    `BaseException.add_note` would express this directly, but `requires-python` is
    `>=3.9`.
    """
    context = f"SceneTest case failed: {cls_name}::{case_name}"
    exc.args = (f"{context}: {exc}", *exc.args[1:]) if exc.args else (context,)


def run_class_cases(  # noqa: PLR0913 -- shared layer-5 entry; kwargs mirror CLI surface
    worker,
    cls_inst,
    cases,
    *,
    callable_obj,
    sub_handles,
    rounds,
    skip_golden,
    enable_chip_swimlane,
    enable_core_swimlane=False,
    core_swimlane_ring_size_mib=0,
    enable_dump_args,
    enable_pmu,
    enable_dep_gen,
    enable_scope_stats,
    enable_swimlane_overhead=False,
    capture_dir=None,
):
    """Execute a pre-filtered list of cases for one class (layers 5-6).

    Caller is responsible for platform/selector/manual filtering. Profiling
    snapshots wrap each case. Execution failures carry the class and case name,
    with the original exception preserved as their cause; the caller decides
    fail-fast vs collect semantics.
    """
    core_swimlane_options: _CoreSwimlaneOptions = {"enable_core_swimlane": True} if enable_core_swimlane else {}
    if enable_core_swimlane and core_swimlane_ring_size_mib:
        core_swimlane_options["core_swimlane_ring_size_mib"] = core_swimlane_ring_size_mib
    cls_name = type(cls_inst).__name__
    callable_spec = getattr(type(cls_inst), "CALLABLE", None)
    framework_diagnostics = not getattr(cls_inst, "MANAGES_DIAGNOSTICS", False)
    diagnostics_on = framework_diagnostics and (
        capture_dir
        or enable_chip_swimlane
        or enable_dump_args
        or enable_core_swimlane
        or enable_pmu
        or enable_dep_gen
        or enable_scope_stats
        or enable_swimlane_overhead
    )
    for case in cases:
        case_label = f"{cls_name}_{case['name']}"
        # Per-case directory the runtime writes into. Required (non-empty) when
        # any diagnostic flag is on; CallConfig::validate() throws otherwise.
        # scope_stats writes below the per-case output prefix, so it uses the
        # same output-prefix allocation as the other diagnostics.
        prefix = capture_dir or (build_output_prefix(case_label) if diagnostics_on else Path(""))
        try:
            cls_inst._run_and_validate(
                worker,
                callable_obj,
                case,
                sub_handles=sub_handles,
                rounds=rounds,
                skip_golden=skip_golden,
                enable_chip_swimlane=enable_chip_swimlane,
                enable_dump_args=enable_dump_args,
                enable_pmu=enable_pmu,
                enable_dep_gen=enable_dep_gen,
                enable_scope_stats=enable_scope_stats,
                output_prefix=str(prefix) if diagnostics_on else "",
                **core_swimlane_options,
            )
        except Exception as exc:
            _name_failing_case(exc, cls_name, case["name"])
            raise
        finally:
            if enable_chip_swimlane and getattr(worker, "_config", {}).get("collect_across_runs"):
                try:
                    worker.flush_diagnostics()
                except RuntimeError as error:
                    logger.warning("[%s] diagnostic flush failed: %s", case_label, error)
            if framework_diagnostics:
                finalize_diagnostic_outputs(
                    case_label,
                    prefix,
                    callable_spec=callable_spec,
                    chip_swimlane=0 if capture_dir else enable_chip_swimlane,
                    dep_gen=enable_dep_gen,
                    scope_stats=enable_scope_stats,
                    swimlane_overhead=enable_swimlane_overhead,
                )


def _describe_mismatch(actual, expected, rtol, atol) -> str:
    """One-line census of a golden mismatch.

    `max_diff` on its own cannot separate "every element is a little off" from
    "three elements are off by 2x while the other 16381 match", and those two
    want opposite responses: the first is a tolerance discussion, the second a
    correctness hunt. The counts and the worst offenders make that visible at the
    failure instead of requiring a local patch to this function to find out.

    `max_diff=` stays first and unchanged so existing logs and triage notes that
    quote it still read the same.
    """
    import torch  # noqa: PLC0415

    # Widen before subtracting so an fp16 difference cannot overflow to inf on
    # its own. Complex is carried rather than dropped because the caller decides
    # failure with torch.allclose, which accepts complex: .float() on a complex
    # tensor discards the imaginary part with only a warning, so an
    # imaginary-only mismatch would be reported as max_diff=0.0 -- the exact
    # misleading number this census exists to replace. abs() of a complex
    # difference is its real magnitude, so everything below stays real.
    work = torch.complex64 if actual.is_complex() or expected.is_complex() else torch.float32
    diff = (actual.to(work) - expected.to(work)).abs()
    finite = torch.isfinite(diff)
    max_diff = float(diff[finite].max()) if bool(finite.any()) else float("nan")
    # Same predicate as the caller's allclose, so over_tol is exactly the set
    # that made this a failure.
    over = ~torch.isclose(actual, expected, rtol=rtol, atol=atol)
    n_over = int(over.sum())

    parts = [
        f"max_diff={max_diff}",
        f"rtol={rtol}",
        f"atol={atol}",
        f"elems={actual.numel()}",
        f"differ={int((actual != expected).sum())}",
        f"over_tol={n_over}",
    ]
    n_nonfinite = int((~finite).sum())
    if n_nonfinite:
        parts.append(f"non_finite={n_nonfinite}")

    worst = min(3, n_over)
    if worst:
        # topk over the offending elements only; nonzero() would allocate one
        # row per mismatch, which is the whole tensor in the all-wrong case.
        ranked = torch.where(over.reshape(-1), diff.reshape(-1), torch.zeros_like(diff.reshape(-1)))
        shape = tuple(actual.shape)
        samples = []
        for flat in torch.topk(ranked, worst).indices.tolist():
            index: list[int] = []
            remainder = flat
            for dim in reversed(shape):
                index.append(remainder % dim)
                remainder //= dim
            key = tuple(reversed(index))
            # .item() rather than float(): it keeps a complex offender intact,
            # which float() cannot represent at all, and reports an integer
            # offender as the integer it is instead of widening it to 1.0.
            samples.append(f"{key}={actual[key].item()!r} vs {expected[key].item()!r}")
        parts.append("worst=[" + ", ".join(samples) + "]")

    return ", ".join(parts)


def _compare_outputs(test_args, golden_args, output_names, rtol, atol):
    """Compare output tensors against golden values."""
    import torch  # noqa: PLC0415

    for name in output_names:
        actual = getattr(test_args, name)
        expected = getattr(golden_args, name)
        if not torch.allclose(actual, expected, rtol=rtol, atol=atol):
            raise AssertionError(f"Golden mismatch on '{name}': {_describe_mismatch(actual, expected, rtol, atol)}")


def compile_chip_callable_spec(spec, platform, runtime, cache_key):
    """Compile a chip entry spec into a memory- and disk-cached ``ChipCallable``.

    The one compile path for a `CALLABLE`-shaped spec dict, whoever owns the
    Worker: the `SceneTestCase` classes below, the `st_worker` pytest fixture,
    and standalone cases that drive an L3 Worker themselves. Key it through
    ``l3_compile_cache_key`` so every path shares one cache entry per
    orchestration.
    """
    from simpler.task_interface import ChipCallable, CoreCallable  # noqa: PLC0415

    from .elf_parser import extract_text_section  # noqa: PLC0415
    from .kernel_compiler import KernelCompiler  # noqa: PLC0415
    from .pto_isa import ensure_pto_isa_root  # noqa: PLC0415

    orch = spec["orchestration"]
    incores = spec["incores"]
    if cache_key in _compile_cache:
        return _compile_cache[cache_key]

    pto_isa_root = ensure_pto_isa_root()
    kc = KernelCompiler(platform=platform)
    is_sim = platform.endswith("sim")
    inc_dirs = kc.get_orchestration_include_dirs(runtime)
    orch_include_dirs, orch_sources = kc.get_orchestration_cache_inputs(runtime)
    orch_units = [orch["source"], *orch_sources]
    orchestration_units: list[tuple[str | Path, list[str | Path]]] = [
        (source, orch_include_dirs) for source in orch_units
    ]
    resolved_extra_dirs = []
    incore_artifact_keys = []
    for k in incores:
        extra = _resolve_incore_include_dirs(k["extra_include_dirs"], k) if k.get("extra_include_dirs") else []
        resolved_extra_dirs.append(extra)
        include_dirs = [
            Path(pto_isa_root) / "include",
            Path(pto_isa_root) / "include" / "pto",
            *kc.get_incore_include_dirs(),
            *inc_dirs,
            *extra,
        ]
        incore_artifact_keys.append(
            compile_incore_artifact_key(
                {
                    "platform": platform,
                    "host_platform": sys.platform,
                    "host_machine": host_platform.machine(),
                    "compiler": kc.incore_compile_cache_token(k["core_type"]),
                },
                k["source"],
                include_dirs,
            )
        )
    compiler_token = kc.compile_cache_token(runtime, [k["core_type"] for k in incores])
    artifact_key = compile_artifact_key(
        {
            "cache_key": cache_key,
            "platform": platform,
            "runtime": runtime,
            "host_platform": sys.platform,
            "host_machine": host_platform.machine(),
            "sanitizers": KernelCompiler._sanitizers,
            "compiler": compiler_token,
            "orchestration": {
                "function_name": orch["function_name"],
                "config_name": orch.get("config_name", ""),
                "signature": orch.get("signature", []),
            },
            "incores": [
                {
                    "func_id": k["func_id"],
                    "core_type": k["core_type"],
                    "signature": k.get("signature", []),
                    "artifact_key": incore_artifact_key,
                }
                for k, incore_artifact_key in zip(incores, incore_artifact_keys)
            ],
        },
        orchestration_units,
    )

    def compile_callable():
        def compile_orchestration():
            with compile_slot():
                return kc.compile_orchestration(runtime, orch["source"])

        def compile_one_incore(k, extra, incore_artifact_key):
            def compile_missing_incore():
                with compile_slot():
                    binary = kc.compile_incore(
                        k["source"],
                        core_type=k["core_type"],
                        pto_isa_root=pto_isa_root,
                        extra_include_dirs=inc_dirs + extra,
                    )
                # The cached representation is determined only by platform, which is in the artifact key.
                return binary if is_sim else extract_text_section(binary)

            return get_or_compile_incore(incore_artifact_key, compile_missing_incore, require_text_alignment=not is_sim)

        max_workers = min(current_compile_workers(), len(incores) + 1)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            orch_future = executor.submit(compile_orchestration)
            incore_futures = [
                executor.submit(
                    compile_one_incore,
                    k,
                    extra,
                    incore_artifact_key,
                )
                for k, extra, incore_artifact_key in zip(incores, resolved_extra_dirs, incore_artifact_keys)
            ]
            orch_binary = orch_future.result()
            incores_binary = [future.result() for future in incore_futures]

        if not (len(incores_binary) == len(incores)):
            raise AssertionError("compiled incore binaries must match the incore specification")
        kernel_binaries = []
        for k, incore in zip(incores, incores_binary):
            kernel_binaries.append(
                (
                    k["func_id"],
                    CoreCallable.build(
                        signature=k.get("signature", []),
                        binary=incore,
                    ),
                )
            )

        return ChipCallable.build(
            signature=orch.get("signature", []),
            func_name=orch["function_name"],
            binary=orch_binary,
            children=kernel_binaries,
            config_name=orch.get("config_name", ""),
        )

    chip_callable = get_or_compile(artifact_key, compile_callable)
    _compile_cache[cache_key] = chip_callable
    return chip_callable


# ---------------------------------------------------------------------------
# @scene_test decorator
# ---------------------------------------------------------------------------


def _validate_case_configs(cls: type) -> None:
    """Validate the framework-owned configuration mappings on a scene-test class."""
    for index, case in enumerate(getattr(cls, "CASES", ())):
        if not isinstance(case, Mapping):
            raise TypeError(f"{cls.__name__}.CASES[{index}] must be a mapping, got {type(case).__name__}")

        case_name = case.get("name", f"index {index}")
        config = case.get("config", {})
        if not isinstance(config, Mapping):
            raise TypeError(
                f"{cls.__name__}.CASES[{index}] ({case_name!r}) config must be a mapping, got {type(config).__name__}"
            )

        unknown_config = sorted(set(config) - _CASE_CONFIG_KEYS)
        if unknown_config:
            raise ValueError(
                f"{cls.__name__}.CASES[{index}] ({case_name!r}) config has unknown keys: "
                f"{', '.join(unknown_config)}; allowed keys: {', '.join(sorted(_CASE_CONFIG_KEYS))}"
            )

        runtime_env = config.get("runtime_env", {})
        if not isinstance(runtime_env, Mapping):
            raise TypeError(
                f"{cls.__name__}.CASES[{index}] ({case_name!r}) config.runtime_env must be a mapping, "
                f"got {type(runtime_env).__name__}"
            )

        unknown_runtime_env = sorted(set(runtime_env) - _RUNTIME_ENV_KEYS)
        if unknown_runtime_env:
            raise ValueError(
                f"{cls.__name__}.CASES[{index}] ({case_name!r}) config.runtime_env has unknown keys: "
                f"{', '.join(unknown_runtime_env)}; allowed keys: {', '.join(sorted(_RUNTIME_ENV_KEYS))}"
            )


def scene_test(
    level: int | SceneTestLevel,
    runtime: str,
    collect_across_runs: bool = False,
    automatic_admission: bool = False,
):
    """Decorator marking a SceneTestCase with level and runtime.

    Platforms are declared per-case in CASES, not here.

    ``automatic_admission`` is test-only metadata for an L3 Worker constructed
    with all admission controls omitted. Explicit controls on such a class
    are contradictory and rejected; existing scenes keep explicit launch depth.

    ``collect_across_runs`` opts the class's Worker into cross-run diagnostic
    retention. It changes when a diagnostic file exists — with it on, ``run()``
    returning no longer implies the artifact is written and
    ``flush_diagnostics()`` is the barrier — so it is off unless a case asks
    for it. Level 3 only, which is where the option exists.
    """
    level_decorator = scene_level(level)

    def decorator(cls):
        level_decorator(cls)
        cls._st_automatic_admission = automatic_admission
        if automatic_admission:
            _scene_admission_kwargs(cls, cls.CASES)
        _validate_case_configs(cls)
        cls._st_runtime = runtime
        cls._st_collect_across_runs = collect_across_runs
        cls_dir = Path(inspect.getfile(cls)).parent
        if hasattr(cls, "CALLABLE"):
            _resolve_callable_paths(cls, cls_dir)
        return cls

    return decorator


# ---------------------------------------------------------------------------
# SceneTestCase base class
# ---------------------------------------------------------------------------


class SceneTestCase:
    """Base class for scene tests at any hierarchy level.

    Subclasses declare CALLABLE, CASES, generate_args(), compute_golden().
    """

    # The standard runner owns its Worker environment and submits eager runs.
    # The mode only classifies Kernel scene tests; Program tests are always eager.
    # Tests using a different execution contract must override these declarations.
    _st_runtime_product = "program"
    _st_execution_mode = "eager"

    CALLABLE: dict = {}
    CASES: list[dict] = []
    RTOL: float = 1e-5
    ATOL: float = 1e-5
    # Class-wide default for `CASES[*]["skip_golden"]`. True means the case has
    # no host-computable expected output — it passes by running clean, and
    # `compute_golden` is never called. Use it for cases whose output depends on
    # a shape only the device knows (e.g. the SPMD grid width the runtime
    # resolved). Prefer a `compare_outputs` override when the output is
    # self-describing enough to still be checked.
    SKIP_GOLDEN: bool = False
    # Overrides require exclusive in-process scene execution. Conflicting runs raise RuntimeError.
    RUNTIME_ENV: dict = {}
    # A custom execution hook may capture separate passes and convert them off-card.
    MANAGES_DIAGNOSTICS: bool = False

    def generate_args(self, params) -> TaskArgsBuilder:
        """Return TaskArgsBuilder with ordered TensorArg/Scalar specs."""
        raise NotImplementedError

    def compute_golden(self, args: TaskArgsBuilder, params) -> None:
        """Compute expected outputs in-place on a cloned TaskArgsBuilder."""
        raise NotImplementedError

    def compare_outputs(self, test_args, golden_args, output_names, params) -> None:
        """Assert the run's outputs match golden. Raises AssertionError on mismatch.

        The default is `torch.allclose` on every output at the class RTOL/ATOL.
        Override to compare a subset, to apply a per-tensor tolerance, or when
        the valid extent of an output is carried in the output itself (a task
        that writes one slot per SPMD block reports the grid width it actually
        ran with, and only that prefix is defined).
        """
        _compare_outputs(test_args, golden_args, output_names, self.RTOL, self.ATOL)

    # ------------------------------------------------------------------
    # Callable compilation
    # ------------------------------------------------------------------

    @classmethod
    def compile_chip_callable(cls, platform):
        """Compile CALLABLE -> ChipCallable (L2). Session-cached."""
        cache_key = (cls.__module__, cls.__qualname__, platform, cls._st_runtime, _pto_isa_compile_cache_token())
        return compile_chip_callable_spec(cls.CALLABLE, platform, cls._st_runtime, cache_key)

    @classmethod
    def _compile_l3_chip_callable(cls, platform, entry):
        """Load or compile one L3 chip callable before Worker initialization."""
        cache_key = l3_compile_cache_key(cls.__module__, cls.__qualname__, entry["name"], platform, cls._st_runtime)
        return compile_chip_callable_spec(entry, platform, cls._st_runtime, cache_key)

    @classmethod
    def _compile_l3_callables(cls, platform):
        """Compile all ChipCallable entries in CALLABLE['callables'] (L3)."""
        compiled = {}
        for entry in cls.CALLABLE["callables"]:
            if "orchestration" in entry:
                name = entry["name"]
                compiled[name] = cls._compile_l3_chip_callable(platform, entry)
                compiled[f"{name}_sig"] = entry["orchestration"].get("signature", [])
        return compiled

    # ------------------------------------------------------------------
    # Worker creation
    # ------------------------------------------------------------------

    @classmethod
    def _create_worker(cls, platform, device_id=0):
        """Create the L2 Worker for the standalone path.

        Mirrors the ``st_worker`` pytest fixture, which yields a ``Worker``
        (not a raw ``ChipWorker``) — ``_run_and_validate_l2`` is shared by both
        paths and calls ``worker.register(...)`` / ``worker.run(handle, ...)``,
        which only the ``Worker`` wrapper exposes.
        """
        from simpler.worker import Worker  # noqa: PLC0415

        w = Worker(
            level=2,
            device_id=device_id,
            platform=platform,
            runtime=cls._st_runtime,
            enable_sdma=_class_wants_sdma(cls),
        )
        w.init()
        return w

    # ------------------------------------------------------------------
    # Default build methods
    # ------------------------------------------------------------------

    def build_callable(self, platform):
        """Build callable for the current level.

        L2: returns ChipCallable.
        L3: returns dict of {name: ChipCallable, name_sig: signature}.
        """
        if self._st_level == 2:
            return self.compile_chip_callable(platform)
        elif self._st_level == 3:
            return self._compile_l3_callables(platform)
        raise ValueError(f"Unsupported level: {self._st_level}")

    def _build_config(
        self,
        config_dict,
        enable_chip_swimlane=0,
        enable_core_swimlane=False,
        enable_dump_args=False,
        enable_pmu=0,
        enable_dep_gen=False,
        enable_scope_stats=False,
        *,
        output_prefix="",
        core_swimlane_ring_size_mib=0,
    ):
        from simpler.task_interface import CallConfig  # noqa: PLC0415

        config = CallConfig()
        # 0 = auto: DeviceRunner uses the architecture default.
        config.aicpu_thread_num = config_dict.get("aicpu_thread_num", 0)
        # Per-task ring sizing (tensormap_and_ringbuffer only; 0 = unset),
        # nested under the "runtime_env" key. This is the only way to size the
        # rings -- there is no process-wide env. Each value is either a scalar
        # (broadcast to every ring) or a list of RUNTIME_ENV_RING_COUNT ints
        # (per-ring); the binding accepts both forms.
        runtime_env = config_dict.get("runtime_env", {})
        config.runtime_env.ring_task_window = runtime_env.get("ring_task_window", 0)
        config.runtime_env.ring_heap = runtime_env.get("ring_heap", 0)
        config.runtime_env.ring_dep_pool = runtime_env.get("ring_dep_pool", 0)
        config.enable_chip_swimlane = enable_chip_swimlane
        config.enable_core_swimlane = enable_core_swimlane
        config.core_swimlane_ring_size_mib = core_swimlane_ring_size_mib
        config.enable_dump_args = enable_dump_args
        config.enable_pmu = enable_pmu  # 0=disabled, >0=enabled with event type
        config.enable_dep_gen = enable_dep_gen
        config.enable_scope_stats = enable_scope_stats
        # `output_prefix` is required by CallConfig::validate() whenever any
        # diagnostic flag is enabled. Caller threads it down from the per-case
        # directory built by build_output_prefix().
        if output_prefix:
            config.output_prefix = str(output_prefix)
        return config

    def _resolve_env(self):
        env = self.RUNTIME_ENV
        if not env:
            return {}
        cls_dir = Path(inspect.getfile(type(self))).parent
        out = {}
        for k, v in env.items():
            s = str(v)
            if (k.endswith("_DIR") or k.endswith("_PATH")) and not Path(s).is_absolute():
                s = str((cls_dir / s).resolve())
            out[k] = s
        return out

    # ------------------------------------------------------------------
    # Run + validate
    # ------------------------------------------------------------------

    def _run_and_validate(  # noqa: PLR0913 -- threads CLI diagnostic flags + case context
        self,
        worker,
        callable_obj,
        case,
        sub_handles=None,
        rounds=1,
        skip_golden=False,
        enable_chip_swimlane=0,
        enable_core_swimlane=False,
        enable_dump_args=False,
        enable_pmu=0,
        enable_dep_gen=False,
        enable_scope_stats=False,
        output_prefix="",
        core_swimlane_ring_size_mib=0,
    ):
        core_swimlane_options: _CoreSwimlaneOptions = {"enable_core_swimlane": True} if enable_core_swimlane else {}
        if enable_core_swimlane and core_swimlane_ring_size_mib:
            core_swimlane_options["core_swimlane_ring_size_mib"] = core_swimlane_ring_size_mib
        if self._st_level == 2:
            self._run_and_validate_l2(
                worker,
                callable_obj,
                case,
                rounds=rounds,
                skip_golden=skip_golden,
                enable_chip_swimlane=enable_chip_swimlane,
                enable_dump_args=enable_dump_args,
                enable_pmu=enable_pmu,
                enable_dep_gen=enable_dep_gen,
                enable_scope_stats=enable_scope_stats,
                output_prefix=output_prefix,
                **core_swimlane_options,
            )
        elif self._st_level == 3:
            self._run_and_validate_l3(
                worker,
                callable_obj,
                sub_handles or {},
                case,
                rounds=rounds,
                skip_golden=skip_golden,
                enable_chip_swimlane=enable_chip_swimlane,
                enable_dump_args=enable_dump_args,
                enable_pmu=enable_pmu,
                enable_dep_gen=enable_dep_gen,
                enable_scope_stats=enable_scope_stats,
                output_prefix=output_prefix,
                **core_swimlane_options,
            )

    def _run_and_validate_l2(  # noqa: PLR0913 -- threads CLI diagnostic flags + case context
        self,
        worker,
        callable_obj,
        case,
        rounds=1,
        skip_golden=False,
        enable_chip_swimlane=0,
        enable_core_swimlane=False,
        enable_dump_args=False,
        enable_pmu=0,
        enable_dep_gen=False,
        enable_scope_stats=False,
        output_prefix="",
        core_swimlane_ring_size_mib=0,
    ):
        params = case.get("params", {})
        config_dict = case.get("config", {})
        skip_golden = skip_golden or bool(case.get("skip_golden", self.SKIP_GOLDEN))
        orch_sig = self.CALLABLE.get("orchestration", {}).get("signature", [])

        # A registration belongs to one Worker and callable. Instance-local
        # storage cannot inherit a parent's handle for a different signature.
        registration = self.__dict__.get("_st_l2_registration")
        if registration is None or registration[0] is not worker or registration[1] is not callable_obj:
            handle = worker.register(callable_obj)
            self._st_l2_registration = (worker, callable_obj, handle)
        else:
            handle = registration[2]

        test_args = self.generate_args(params)
        with _child_memory_args(worker, test_args, orch_sig) as child_args:
            chip_args, output_names = _build_l2_ref_args(test_args, orch_sig, worker, child_args=child_args)
            host_memory_outputs = [name for name in output_names if name not in child_args.tensors]
            child_memory_outputs = [name for name in output_names if name in child_args.tensors]

            golden_args = None
            if not skip_golden:
                golden_args = test_args.clone()
                with _golden_thread_cap():
                    initial_golden = {name: getattr(golden_args, name).clone() for name in host_memory_outputs}
                    for golden_round in range(rounds if child_memory_outputs else 1):
                        if golden_round:
                            for name, initial in initial_golden.items():
                                getattr(golden_args, name).copy_(initial)
                        self.compute_golden(golden_args, params)

            _log_torch_backend_autoload_once()

            # Save initial output tensor values for reset between rounds
            initial_outputs = {}
            if rounds > 1:
                for name in host_memory_outputs:
                    initial_outputs[name] = getattr(test_args, name).clone()

            # Execute rounds. The platform emits `[STRACE]` host/device markers to
            # stderr on every run; multi-round timing is obtained by teeing stderr
            # to a file and parsing it offline with
            # `python -m simpler_setup.tools.strace_timing <log> --rounds-table`
            # (the scene test no longer captures/parses inline). See
            # docs/dfx/l2-timing.md.
            for round_idx in range(rounds):
                if round_idx > 0:
                    for name, initial in initial_outputs.items():
                        getattr(test_args, name).copy_(initial)

                # Every diagnostic reaching this loop is already multi-round-safe:
                # effective_diagnostic_options zeroes all of them when rounds > 1,
                # so no per-round masking belongs here.
                config = self._build_config(
                    config_dict,
                    enable_chip_swimlane=enable_chip_swimlane,
                    enable_core_swimlane=enable_core_swimlane,
                    core_swimlane_ring_size_mib=core_swimlane_ring_size_mib,
                    enable_dump_args=enable_dump_args,
                    enable_pmu=enable_pmu,
                    enable_dep_gen=enable_dep_gen,
                    enable_scope_stats=enable_scope_stats,
                    output_prefix=output_prefix,
                )

                with _temporary_env(self._resolve_env()):
                    worker.run(handle, chip_args, config=config)

                if not skip_golden and not child_memory_outputs:
                    self.compare_outputs(test_args, golden_args, output_names, params)
            if not skip_golden and child_memory_outputs:
                child_args.copy_back(test_args, child_memory_outputs)
                self.compare_outputs(test_args, golden_args, output_names, params)

    def _run_and_validate_l3(  # noqa: PLR0913 -- threads CLI diagnostic flags + L3 ns context
        self,
        worker,
        compiled_callables,
        sub_handles,
        case,
        rounds=1,
        skip_golden=False,
        enable_chip_swimlane=0,
        enable_core_swimlane=False,
        enable_dump_args=False,
        enable_pmu=0,
        enable_dep_gen=False,
        enable_scope_stats=False,
        output_prefix="",
        core_swimlane_ring_size_mib=0,
    ):
        params = case.get("params", {})
        config_dict = case.get("config", {})
        skip_golden = skip_golden or bool(case.get("skip_golden", self.SKIP_GOLDEN))

        # Build args
        test_args = self.generate_args(params)
        if any(isinstance(spec, TensorArg) and spec.child_memory for spec in test_args.specs):
            raise ValueError("SceneTest child_memory declarations require L2")

        # Compute golden (unless skip_golden)
        golden_args = None
        if not skip_golden:
            golden_args = test_args.clone()
            with _golden_thread_cap():
                self.compute_golden(golden_args, params)

        # Eager Worker.init() forked the chip/sub children before generate_args
        # ran, so move test_args' host tensors into born-shared buffers the
        # children can see. Golden was cloned above from the original host data;
        # reset, dispatch, and compare below all operate on the rehosted views.
        rehosted = _RehostedTaskArgs(worker, test_args)
        try:
            _log_torch_backend_autoload_once()

            # Save initial tensor values for reset between rounds
            all_tensor_names = test_args.tensor_names()
            initial_tensors = {}
            if rounds > 1:
                for name in all_tensor_names:
                    initial_tensors[name] = getattr(test_args, name).clone()

            # Build CallableNamespace: compiled ChipCallables + sub callable IDs
            ns = CallableNamespace({**compiled_callables, **sub_handles})

            # Get orch function (plain function from CALLABLE)
            orch_fn = self.CALLABLE["orchestration"]

            # Execute rounds. As for L2 (see _run_and_validate_l2), per-round
            # timing is obtained offline from the `[STRACE]` stderr markers via
            # `strace_timing --rounds-table`; the L3 chip children emit their own
            # markers (grouped by (pid, inv)), so multi-round works without any
            # inline fd capture here.
            for round_idx in range(rounds):
                if round_idx > 0:
                    for name, initial in initial_tensors.items():
                        getattr(test_args, name).copy_(initial)

                # See _run_and_validate_l2: the per-round masking is dead code
                # under the existing upstream gate. Keep parity by passing through.
                config = self._build_config(
                    config_dict,
                    enable_chip_swimlane=enable_chip_swimlane,
                    enable_core_swimlane=enable_core_swimlane,
                    core_swimlane_ring_size_mib=core_swimlane_ring_size_mib,
                    enable_dump_args=enable_dump_args,
                    enable_pmu=enable_pmu,
                    enable_dep_gen=enable_dep_gen,
                    enable_scope_stats=enable_scope_stats,
                    output_prefix=output_prefix,
                )

                # Orch fn signature: (orch, args, cfg) — inner fn forwards to
                # the user's scene orch which takes (orch, callables, task_args, config).
                def task_orch(orch, _args, _cfg, _ns=ns, _test_args=test_args, _config=config):
                    orch_fn(orch, _ns, _test_args, _config)

                with _temporary_env(self._resolve_env()):
                    # The config reaches the chips through the orchestration
                    # closure, but its output prefix also enables this process
                    # tree's stable Host-log spool (`Worker._submit_l3_locked`).
                    # Without it the L3 scheduler's `node.*` spans go to stderr,
                    # while the chip children export only capture-local clock
                    # logs, and the merged swimlane has no scheduler lane to
                    # draw. At L3
                    # the submit's own config is read for nothing else, and
                    # `task_orch` discards the copy it is handed.
                    worker.run(task_orch, config=config)

                if not skip_golden:
                    self.compare_outputs(test_args, golden_args, all_tensor_names, params)
        finally:
            rehosted.release()

    # ------------------------------------------------------------------
    # pytest auto test method
    # ------------------------------------------------------------------

    @staticmethod
    def _effective_enable_chip_swimlane(request) -> int:
        """Return the multi-round-safe chip-swimlane level for extension hooks."""
        return effective_diagnostic_options(
            request.config.getoption("--rounds", default=1),
            chip_swimlane=request.config.getoption("--enable-chip-swimlane", default=0) or 0,
            dump_args=0,
            pmu=0,
            dep_gen=False,
            scope_stats=False,
            swimlane_overhead=False,
            warn=False,
        ).chip_swimlane

    @staticmethod
    def _effective_enable_dep_gen(request) -> bool:
        """Return the multi-round-safe dep-gen setting for extension hooks.

        Subclass hooks use the same effective-value rule as the main run path
        without emitting an additional user-facing warning.
        """
        return effective_diagnostic_options(
            request.config.getoption("--rounds", default=1),
            chip_swimlane=0,
            dump_args=0,
            pmu=0,
            dep_gen=request.config.getoption("--enable-dep-gen", default=False),
            scope_stats=False,
            swimlane_overhead=False,
            warn=False,
        ).dep_gen

    def test_run(self, st_platform, st_worker, request):
        """Auto test method — runs matching cases for the current platform."""
        matched = self._matching_cases(st_platform, request)
        manual_mode = request.config.getoption("--manual", default="exclude")
        if not matched:
            # Skip before building and before control returns to subclass
            # overrides: no case ran, so their post-run validators must not run.
            import pytest  # noqa: PLC0415

            pytest.skip(f"No cases matched {type(self).__name__} (platform={st_platform}, manual={manual_mode})")

        rounds = request.config.getoption("--rounds", default=1)
        skip_golden = request.config.getoption("--skip-golden", default=False)
        enable_chip_swimlane = request.config.getoption("--enable-chip-swimlane", default=0) or 0
        enable_dump_args = dump_args_level(request.config.getoption("--dump-args", default="off"))
        enable_pmu = request.config.getoption("--enable-pmu", default=0)
        enable_core_swimlane = request.config.getoption("--enable-core-swimlane", default=False)
        enable_dep_gen = request.config.getoption("--enable-dep-gen", default=False)
        enable_scope_stats = request.config.getoption("--enable-scope-stats", default=False)
        enable_swimlane_overhead = request.config.getoption("--enable-swimlane-overhead", default=False)
        diagnostics = effective_diagnostic_options(
            rounds,
            chip_swimlane=enable_chip_swimlane,
            core_swimlane=enable_core_swimlane,
            dump_args=enable_dump_args,
            pmu=enable_pmu,
            dep_gen=enable_dep_gen,
            scope_stats=enable_scope_stats,
            swimlane_overhead=enable_swimlane_overhead,
        )
        enable_chip_swimlane = diagnostics.chip_swimlane
        enable_core_swimlane = diagnostics.core_swimlane
        enable_dump_args = diagnostics.dump_args
        enable_pmu = diagnostics.pmu
        enable_dep_gen = diagnostics.dep_gen
        enable_scope_stats = diagnostics.scope_stats
        enable_swimlane_overhead = diagnostics.swimlane_overhead

        capture_dir = None
        if request.config.getoption("--enable-memory-trace", False) or request.config.getoption(
            "--enable-sync-trace", False
        ):
            from .tools.wse.runner import capture_directory  # noqa: PLC0415

            capture_dir = capture_directory()
        callable_obj = self.build_callable(st_platform)
        sub_handles = getattr(type(self), "_st_sub_handles", {})
        # For L3, use registered chip handles instead of raw ChipCallable
        # objects.
        chip_handles = getattr(type(self), "_st_chip_handles", {})
        if self._st_level == 3 and chip_handles:
            callable_obj = {**chip_handles}

        run_class_cases(
            st_worker,
            self,
            matched,
            callable_obj=callable_obj,
            sub_handles=sub_handles,
            rounds=rounds,
            skip_golden=skip_golden,
            enable_chip_swimlane=enable_chip_swimlane,
            enable_core_swimlane=enable_core_swimlane,
            core_swimlane_ring_size_mib=request.config.getoption("--core-swimlane-ring-size-mib", default=0),
            enable_dump_args=enable_dump_args,
            enable_pmu=enable_pmu,
            enable_dep_gen=enable_dep_gen,
            enable_scope_stats=enable_scope_stats,
            enable_swimlane_overhead=enable_swimlane_overhead,
            capture_dir=capture_dir,
        )

    def _matching_cases(self, st_platform, request):
        """Return cases selected by the platform, case, and manual filters."""
        raw_selectors = request.config.getoption("--case", default=None) or []
        selectors = [_parse_case_selector(v) for v in raw_selectors]
        manual_mode = request.config.getoption("--manual", default="exclude")
        cls_name = type(self).__name__
        matched = []
        for case in self.CASES:
            if st_platform not in case["platforms"]:
                continue
            if not _match_selectors(cls_name, case["name"], selectors):
                continue
            is_manual = is_manual_scene_case(request.node, case, st_platform)
            if manual_mode == "exclude" and is_manual:
                continue
            if manual_mode == "only" and not is_manual:
                continue
            matched.append(case)
        return matched

    # ------------------------------------------------------------------
    # Standalone entry point
    # ------------------------------------------------------------------

    @staticmethod
    def run_module(module_name):  # noqa: PLR0912, PLR0915 -- CLI parsing + dispatch; branches map to user-facing flags
        """Standalone entry: ``if __name__ == "__main__": SceneTestCase.run_module(__name__)``.

        Supports -d as either a single id or a range ("0-7"). When more than
        one device is provided (or any L3 case needs more than its single
        device), the outer invocation becomes a test dispatcher that spawns
        per-case subprocesses via ``parallel_scheduler``; each child re-enters
        this function in single-group mode via ``--resource-child``.
        """
        import argparse  # noqa: PLC0415

        parser = argparse.ArgumentParser()
        parser.add_argument("-p", "--platform", required=True)
        parser.add_argument(
            "-d",
            "--device",
            type=str,
            default="0",
            help="Device id or range ('0', '4-7', '0,2,5')",
        )
        parser.add_argument(
            "--sanitizer",
            default="none",
            help=(
                "Run against sanitizer-built binaries (asan/ubsan/tsan or raw -fsanitize "
                "tokens). Must match the installed runtime's SIMPLER_SANITIZER and needs "
                "the runtime preloaded, e.g. LD_PRELOAD=$(g++ -print-file-name=libasan.so)."
            ),
        )
        parser.add_argument(
            "--case",
            action="append",
            default=None,
            help="Case selector; repeatable. Forms: 'Foo' (any class), 'ClassA::Foo', 'ClassA::'",
        )
        parser.add_argument(
            "--manual",
            choices=["exclude", "include", "only"],
            default="exclude",
            help="Manual case handling: exclude (default), include, only",
        )
        parser.add_argument("--rounds", type=int, default=1, help="Run each case N times (default: 1)")
        parser.add_argument("--skip-golden", action="store_true", help="Skip golden comparison (benchmark mode)")
        add_wse_trace_options(parser.add_argument)
        parser.add_argument(
            "--enable-chip-swimlane",
            nargs="?",
            const=4,
            default=0,
            type=int,
            metavar="PERF_LEVEL",
            help="Enable chip swimlane. Bare flag=level 4 (full). "
            "1=AICore timing, 2=+dispatch/fanout, 3=+sched phases, 4=+orch phases",
        )
        parser.add_argument(
            "--core-swimlane-ring-size-mib",
            type=int,
            default=0,
            help="A5 Core Swimlane ring payload in MiB per physical sub-core. "
            "Zero inherits the worker size (initially 32).",
        )
        parser.add_argument(
            "--enable-core-swimlane",
            action="store_true",
            default=False,
            help="Capture Core Swimlane on A5 hardware (writes "
            "<output_prefix>/core_swimlane/raw/). Independent of "
            "--enable-chip-swimlane; not implied by any chip-swimlane level.",
        )
        parser.add_argument(
            "--dump-args",
            nargs="?",
            const=1,
            type=int,
            default=0,
            help="Dump per-task args at runtime. Level: 0=off, 1=partial (only "
            "args selected via Arg::dump(...), default when given without a value), "
            "2=hybrid (all tasks' JSON metadata; args marked via Arg::dump(...) also "
            "write payload; used by simpler_setup.tools.core_swimlane for Core "
            "swimlane simulator replay), 3=full (every task, every arg).",
        )
        parser.add_argument(
            "--enable-dep-gen",
            action="store_true",
            help="Enable dep_gen capture (disabled when --rounds > 1)",
        )
        parser.add_argument(
            "--enable-pmu",
            nargs="?",
            const=2,
            default=0,
            type=int,
            metavar="EVENT_TYPE",
            help="Enable PMU collection. Bare flag = PIPE_UTILIZATION(2). "
            "Pass event type to override (e.g. --enable-pmu 4)",
        )
        parser.add_argument(
            "--enable-scope-stats",
            action="store_true",
            default=False,
            help="Enable per-scope peak collection and emit <output_prefix>/scope_stats/scope_stats.jsonl "
            "(per-scope ring-fill peaks).",
        )
        parser.add_argument(
            "--enable-swimlane-overhead",
            action="store_true",
            default=False,
            help="Add the 8 Overhead Analysis counter tracks (per-engine "
            "idle/ready/overhead + system all/has overhead) to the swimlane "
            "JSON. Requires --enable-chip-swimlane + deps.json (re-run with "
            "--enable-dep-gen if absent).",
        )
        parser.add_argument(
            "--runtime",
            default=None,
            help="Only run classes with this _st_runtime",
        )
        parser.add_argument(
            "--level",
            type=int,
            # SceneTestCase reaches level 2 and 3 only: build_callable rejects
            # anything else, and the NETWORK1 scene tests are plain pytest
            # functions rather than classes. Should a class ever reach L4,
            # mirror the pytest-side multi-Rank swimlane guard here first —
            # rankN numbering is per L3 Worker and collides above it.
            choices=[2, 3],
            default=None,
            help="Only run classes with this _st_level",
        )
        parser.add_argument("--resource-child", action="store_true", help=argparse.SUPPRESS)
        parser.add_argument(
            "-x", "--exitfirst", action="store_true", help="Stop on first failing case (matches pytest -x)"
        )
        parser.add_argument(
            "--max-parallel",
            default="auto",
            help=(
                "Max in-flight subprocesses (make-style); decouples -d pool size from "
                "parallelism. 'auto' = min(nproc, len(-d)) on sim, len(-d) on hardware. "
                "Use e.g. '--max-parallel 2' to throttle sim on a CPU-constrained CI "
                "runner without shrinking -d. No short form — pytest reserves lowercase "
                "shorts; standalone mirrors that restriction for consistency."
            ),
        )
        parser.add_argument(
            "--log-level",
            choices=LOG_LEVEL_CHOICES,
            default=DEFAULT_LOG_LEVEL,
            help=f"Simpler logger level (debug/info/timing/warn/error/null; default {DEFAULT_LOG_LEVEL})",
        )
        args = parser.parse_args()
        if (args.enable_memory_trace or args.enable_sync_trace) and args.platform != "wsesim":
            parser.error("--enable-memory-trace and --enable-sync-trace require --platform wsesim")
        configure_logging(args.log_level)

        # Match the per-test kernel/orchestration compile to the runtime's
        # sanitizer, and require the runtime preloaded — same as conftest, since
        # the standalone path skips it.
        from . import sanitizers as _san  # noqa: PLC0415

        _san_tokens = _san.resolve(args.sanitizer)
        if _san_tokens:
            try:
                _san.validate(_san_tokens)
            except ValueError as e:
                parser.error(f"--sanitizer={args.sanitizer}: {e}")
            from .kernel_compiler import KernelCompiler  # noqa: PLC0415

            KernelCompiler._sanitizers = _san_tokens
            _lib = _san.preload_lib(_san_tokens)
            if _lib and not _san.is_runtime_loaded(_lib):
                parser.error(
                    f"--sanitizer={args.sanitizer} needs the {_lib} runtime preloaded. Re-run with:\n"
                    f"  {_san.preload_command(_san_tokens, args.platform)} python {module_name} ..."
                )

        # Resolved before the eager PTO-ISA checkout below so a rejected flag
        # combination costs no clone.
        try:
            diagnostics = effective_diagnostic_options(
                1 if args.enable_memory_trace or args.enable_sync_trace else args.rounds,
                chip_swimlane=args.enable_chip_swimlane,
                core_swimlane=args.enable_core_swimlane,
                dump_args=args.dump_args,
                pmu=args.enable_pmu,
                dep_gen=args.enable_dep_gen,
                scope_stats=args.enable_scope_stats,
                swimlane_overhead=args.enable_swimlane_overhead,
            )
        except ValueError as e:
            parser.error(str(e))
        args.enable_chip_swimlane = diagnostics.chip_swimlane
        args.enable_core_swimlane = diagnostics.core_swimlane
        args.dump_args = diagnostics.dump_args
        args.enable_pmu = diagnostics.pmu
        args.enable_dep_gen = diagnostics.dep_gen
        args.enable_scope_stats = diagnostics.scope_stats
        args.enable_swimlane_overhead = diagnostics.swimlane_overhead

        # Eager pin checkout for kernel/orchestration compiles that pass
        # pto_isa_root explicitly. Do not export PTO_ISA_ROOT (#1403).
        ensure_pto_isa_root(verbose=True)

        from .parallel_scheduler import default_max_parallel, device_range_to_list  # noqa: PLC0415

        device_ids = device_range_to_list(args.device)
        if not device_ids:
            print("ERROR: --device must be a non-empty id or range", file=sys.stderr)
            sys.exit(2)
        args.device_ids = device_ids
        # Keep ``args.device`` as an int for paths that expect a single id
        # (profiling snapshots, device-id binding inside one worker). In child
        # mode this is the single allocated id; in parent mode we use the first
        # slot but the dispatcher doesn't actually run tests here.
        args.device = device_ids[0]

        # Resolve --max-parallel; 'auto' is CPU-aware on sim and device-count on hardware.
        if args.max_parallel in (None, "", "auto"):
            args.max_parallel = default_max_parallel(args.platform, device_ids)
        else:
            try:
                args.max_parallel = int(args.max_parallel)
            except (TypeError, ValueError):
                print(f"ERROR: --max-parallel must be 'auto' or an integer, got {args.max_parallel!r}", file=sys.stderr)
                sys.exit(2)
            if args.max_parallel < 1:
                print(f"ERROR: --max-parallel must be >= 1, got {args.max_parallel}", file=sys.stderr)
                sys.exit(2)
        # Profiling + parallelism is safe: each test case sets its own
        # `output_prefix` on CallConfig (see run_class_cases) so diagnostic
        # artifacts land in distinct directories with no shared filenames.

        module = sys.modules[module_name]
        test_classes = _discover_module_test_classes(module)

        # Apply --runtime/--level filters for both parent and child runs.
        if args.runtime is not None:
            test_classes = [c for c in test_classes if getattr(c, "_st_runtime", None) == args.runtime]
        if args.level is not None:
            test_classes = [c for c in test_classes if getattr(c, "_st_level", None) == args.level]
        if not test_classes:
            print(
                f"No matching classes (runtime={args.runtime}, level={args.level})",
                file=sys.stderr,
            )
            sys.exit(0)

        selectors = [_parse_case_selector(v) for v in (args.case or [])]
        try:
            selected = _select_cases(test_classes, args.platform, selectors, args.manual)
        except ValueError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            sys.exit(2)

        selected_by_cls: dict[type, list[dict]] = {}
        for cls, case in selected:
            selected_by_cls.setdefault(cls, []).append(case)

        # A dispatcher child runs inline without spawning further subprocesses.
        child_mode = args.resource_child

        if not child_mode:
            has_multi_dev_case = any(
                int(case.get("config", {}).get("device_count", 1)) > 1
                for cases in selected_by_cls.values()
                for case in cases
            )
            has_multiple_groups = len({(cls._st_runtime, cls._st_level) for cls in selected_by_cls}) > 1
            needs_orchestration = len(device_ids) > 1 or has_multi_dev_case or has_multiple_groups
            if needs_orchestration:
                ok = _dispatch_test_phases_standalone(module_name, selected_by_cls, args)
                sys.exit(0 if ok else 1)

        capture_dir = None
        if args.enable_memory_trace or args.enable_sync_trace:
            from .tools.wse.runner import capture_directory, capture_standalone_cases  # noqa: PLC0415

            capture_dir = capture_directory()
            if capture_dir is None:
                capture_standalone_cases(module, selected, args)
                return

        # ----- Inline execution (single group or child mode) -----
        by_rt_level = _standalone_worker_groups(selected_by_cls)

        ok = True
        for (runtime, level, capacity, retention, _automatic), group in by_rt_level.items():
            retained = "  Cross-run retention: on" if retention else ""
            print(f"\n=== Runtime: {runtime}  Level: {level}  Pipeline depth: {capacity or 'default'}{retained} ===")
            worker, per_class_sub_handles, per_class_chip_handles = _create_standalone_worker(
                group, level, args, selected_by_cls
            )
            try:
                for cls in group:
                    inst = cls()
                    callable_obj = inst.build_callable(args.platform)
                    sub_handles = per_class_sub_handles.get(cls, {})
                    chip_handles = per_class_chip_handles.get(cls, {})
                    # For L3: merge chip handles into callable_obj (replacing
                    # ChipCallable objects with their registered handle).
                    if level == 3 and chip_handles:
                        callable_obj = {**chip_handles}
                    for case in selected_by_cls[cls]:
                        label = f"{cls.__name__}::{case['name']}"
                        # Newline-terminated: the run emits [STRACE] markers to
                        # stderr mid-case, which would otherwise concatenate onto
                        # this line in a merged (2>&1) view. PASSED/FAILED below
                        # repeat the label so each line stands alone.
                        print(f"  {label} ...", flush=True)
                        try:
                            run_class_cases(
                                worker,
                                inst,
                                [case],
                                callable_obj=callable_obj,
                                sub_handles=sub_handles,
                                rounds=args.rounds,
                                skip_golden=args.skip_golden,
                                enable_chip_swimlane=args.enable_chip_swimlane,
                                enable_core_swimlane=args.enable_core_swimlane,
                                core_swimlane_ring_size_mib=args.core_swimlane_ring_size_mib,
                                enable_dump_args=args.dump_args,
                                enable_pmu=args.enable_pmu,
                                enable_dep_gen=args.enable_dep_gen,
                                enable_scope_stats=args.enable_scope_stats,
                                enable_swimlane_overhead=args.enable_swimlane_overhead,
                                capture_dir=capture_dir,
                            )
                            print(f"  {label} PASSED")
                        except Exception as e:  # noqa: BLE001
                            print(f"  {label} FAILED: {e}")
                            ok = False
                            if args.exitfirst:
                                raise SystemExit(1) from None
            finally:
                worker.close()

        sys.exit(0 if ok else 1)


def _print_capture_paths(args, result):
    if args.platform == "wsesim" and (args.enable_memory_trace or args.enable_sync_trace):
        for line in result.output.splitlines():
            if line.startswith("WSE DFX: "):
                print(line, flush=True)


def _standalone_child_args(args):
    common = ["-p", args.platform, "--manual", args.manual, "--log-level", args.log_level]
    if args.exitfirst:
        common.append("--exitfirst")
    if args.sanitizer != "none":
        common += ["--sanitizer", args.sanitizer]
    if args.rounds != 1:
        common += ["--rounds", str(args.rounds)]
    if args.skip_golden:
        common.append("--skip-golden")
    if args.enable_chip_swimlane:
        common += ["--enable-chip-swimlane", str(args.enable_chip_swimlane)]
    if args.platform == "wsesim":
        if args.enable_memory_trace:
            common.append("--enable-memory-trace")
        if args.enable_sync_trace:
            common.append("--enable-sync-trace")
    if args.dump_args:
        common += ["--dump-args", str(args.dump_args)]
    if args.enable_pmu:
        common += ["--enable-pmu", str(args.enable_pmu)]
    if args.enable_core_swimlane:
        common.append("--enable-core-swimlane")
    if args.core_swimlane_ring_size_mib:
        common += ["--core-swimlane-ring-size-mib", str(args.core_swimlane_ring_size_mib)]
    if args.enable_dep_gen:
        common.append("--enable-dep-gen")
    if args.enable_scope_stats:
        common.append("--enable-scope-stats")
    if args.enable_swimlane_overhead:
        common.append("--enable-swimlane-overhead")
    return common


def _dispatch_test_phases_standalone(module_name, selected_by_cls, args):  # noqa: PLR0912 -- L3 + L2 phases + chunking + fail-fast
    """Parent-mode test dispatcher for run_module.

    L3 phase: one subprocess per class, scheduled by device count.
    L2 phase: per-runtime fanout — up to max_parallel concurrent subprocesses,
    each owning one device and running its round-robin chunk of classes.

    Returns True on full success, False if any child failed.
    """
    from .parallel_scheduler import Job, format_device_range, run_jobs  # noqa: PLC0415

    module = sys.modules[module_name]
    # Path to the user's test script — sys.argv[0] is the script they invoked.
    script = os.path.abspath(getattr(module, "__file__", sys.argv[0]))

    common = _standalone_child_args(args)

    # ----- L3 phase: one subprocess per class (not per case).
    # The child's _create_standalone_worker allocates max(cls.CASES.device_count)
    # for the whole class, so the scheduler must grant the class-level max,
    # otherwise a class with a 4-device case can't run any of its 1-device
    # cases when we dispatch them individually with --device <1>. Cases inside
    # a class still run serially in the child, reusing the L3 Worker.
    l3_jobs = []
    for cls, cases in selected_by_cls.items():
        if cls._st_level != 3:
            continue
        if not cases:
            continue
        class_dev_count = max(int(c.get("config", {}).get("device_count", 1)) for c in cases)
        label = f"L3 {cls.__name__} (rt={cls._st_runtime}, dev={class_dev_count})"

        def _build(ids, _cls=cls.__name__, _rt=cls._st_runtime):
            return [
                sys.executable,
                script,
                *common,
                "-d",
                format_device_range(ids),
                "--case",
                f"{_cls}::",
                "--runtime",
                _rt,
                "--level",
                "3",
                "--resource-child",
            ]

        # Per-case output_prefix is chosen inside the child by run_class_cases,
        # so no env var is needed to scope concurrent jobs.
        l3_jobs.append(Job(label=label, device_count=class_dev_count, build_cmd=_build))

    l3_failed = False
    if l3_jobs:
        print(
            f"\n{'=' * 60}\n  L3 phase: {len(l3_jobs)} case(s), pool={args.device_ids}, "
            f"max_parallel={args.max_parallel}\n{'=' * 60}\n"
        )

        def _on_done(res):
            _print_capture_paths(args, res)
            tag = "PASSED" if res.returncode == 0 else f"FAILED (rc={res.returncode})"
            print(f"  {res.label}: {tag} on devices {res.device_ids}", flush=True)

        try:
            results = run_jobs(
                l3_jobs,
                args.device_ids,
                max_parallel=args.max_parallel,
                fail_fast=args.exitfirst,
                on_job_done=_on_done,
            )
        except ValueError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return False
        l3_failed = any(r.returncode != 0 for r in results)
        if l3_failed and args.exitfirst:
            return False

    # ----- L2 phase: runtimes serial (CANN isolation); within a runtime, fan
    # out classes across device_ids as one subprocess per device. Each child
    # owns one ChipWorker and runs its chunk of classes back-to-back (layer-4
    # reuse). Single-device case reduces to one subprocess per runtime.
    l2_by_runtime: dict[str, list[type]] = {}
    for cls in selected_by_cls:
        if cls._st_level == 2:
            l2_by_runtime.setdefault(cls._st_runtime, []).append(cls)

    l2_failed = False
    for rt in sorted(l2_by_runtime):
        classes = l2_by_runtime[rt]
        # Chunk count = min(--max-parallel, number of classes). We intentionally do NOT
        # include len(device_ids) here: each chunk uses 1 device and at most
        # max_parallel chunks run concurrently, so a larger device pool just
        # leaves unused ids. Fewer, larger chunks also amortize ChipWorker
        # init (layer-4 reuse) over more cases.
        n = min(args.max_parallel, len(classes))
        if n == 0:
            continue
        # Round-robin distribute classes to N children.
        chunks: list[list[type]] = [[] for _ in range(n)]
        for i, cls in enumerate(classes):
            chunks[i % n].append(cls)

        header = f"  L2 Runtime: {rt}" + (f"  [fanout n={n}]" if n > 1 else "")
        print(f"\n{'=' * 60}\n{header}\n{'=' * 60}\n")

        l2_jobs = []
        for i, chunk in enumerate(chunks):
            if not chunk:
                continue
            dev = args.device_ids[i]
            case_filters: list[str] = []
            for cls in chunk:
                # User-supplied selectors still filter; we scope to this chunk's
                # classes using "ClassName::<case>" or "ClassName::" (whole class).
                for sel in args.case or []:
                    if "::" in sel:
                        sel_cls, sel_case = sel.split("::", 1)
                        if not sel_cls or sel_cls == cls.__name__:
                            case_filters.append(f"{cls.__name__}::{sel_case}" if sel_case else f"{cls.__name__}::")
                    else:
                        # Bare selector "Foo" = case name in any class — forward as-is,
                        # but still scope to this chunk's classes.
                        case_filters.append(f"{cls.__name__}::{sel}")
                if not args.case:
                    case_filters.append(f"{cls.__name__}::")
            label = f"L2 {rt} dev={dev} ({len(chunk)} class(es))"

            def _build(ids, _rt=rt, _dev=dev, _filters=tuple(case_filters)):
                cmd = [
                    sys.executable,
                    script,
                    *common,
                    "-d",
                    str(_dev),
                    "--runtime",
                    _rt,
                    "--level",
                    "2",
                    "--resource-child",
                ]
                for f in _filters:
                    cmd += ["--case", f]
                return cmd

            # device_count=1 for L2 fanout children (each child uses one slot).
            # Per-case output_prefix is chosen inside the child by run_class_cases,
            # so no env var is needed to scope concurrent jobs.
            l2_jobs.append(Job(label=label, device_count=1, build_cmd=_build))

        # Use the same scheduler: pool=device_ids, fail_fast=exitfirst. This
        # gives us automatic parallelism + SIGTERM on fail-fast.
        def _on_l2_done(res):
            _print_capture_paths(args, res)
            tag = "PASSED" if res.returncode == 0 else f"FAILED (rc={res.returncode})"
            print(f"  {res.label}: {tag}", flush=True)

        try:
            results = run_jobs(
                l2_jobs,
                args.device_ids,
                max_parallel=args.max_parallel,
                fail_fast=args.exitfirst,
                on_job_done=_on_l2_done,
            )
        except ValueError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            l2_failed = True
            if args.exitfirst:
                break
            continue

        if any(r.returncode != 0 for r in results):
            l2_failed = True
            if args.exitfirst:
                break

    return not (l3_failed or l2_failed)


def _create_standalone_worker(group, level, args, selected_by_cls):
    """Create a Worker for a (runtime, level) group in run_module.

    ``level`` is passed explicitly by the caller; do not read it from
    ``group[0]._st_level`` because groups are now keyed on (runtime, level)
    and mixed-level files are allowed.

    ``selected_by_cls`` is the dict of the cases that will actually run (after
    ``--case`` / ``--manual`` / platform filtering). L3 ``max_devices`` /
    ``max_sub_workers`` must be computed from these, not from ``cls.CASES``:
    otherwise a manual case with a larger ``device_count`` inflates the
    allocation even when it isn't scheduled.

    Returns ``(worker, per_class_sub_handles, per_class_chip_handles)`` for both
    L2 and L3 so the caller can unpack uniformly. L2 has neither sub
    callables nor pre-registered chip callables, so both dicts are empty.
    """
    first_cls = group[0]
    if level == 2:
        return first_cls._create_worker(args.platform, args.device), {}, {}

    from simpler.worker import Worker  # noqa: PLC0415

    max_devices = max(
        (c.get("config", {}).get("device_count", 1) for cls in group for c in selected_by_cls.get(cls, [])),
        default=1,
    )
    max_subs = max(
        (c.get("config", {}).get("num_sub_workers", 0) for cls in group for c in selected_by_cls.get(cls, [])),
        default=0,
    )
    modes = {bool(getattr(cls, "_st_automatic_admission", False)) for cls in group}
    if len(modes) > 1:
        raise SystemExit("one Worker cannot serve both automatic and explicit admission scenes")
    policies = [_scene_admission_kwargs(cls, selected_by_cls.get(cls, [])) for cls in group]
    capacities = {policy.get("pipeline_depth", 0) for policy in policies}
    if len(capacities) > 1:
        raise SystemExit(f"one Worker cannot serve pipeline_depth values {sorted(capacities)}")
    admission_kwargs = {}
    if not modes.pop():
        # Existing explicit classes sharing a Worker retain their conservative minimum.
        admission_kwargs["launch_depth"] = min(policy["launch_depth"] for policy in policies)
        capacity = capacities.pop()
        if capacity:
            admission_kwargs["pipeline_depth"] = capacity
    # Not reconciled here either, and for a second reason on top of capacity's: retention changes
    # what `run()` returning means, so neither answer is safe to pick for a class that chose the
    # other. The caller partitions on it (see `_standalone_worker_groups`); this refusal is what a
    # caller that grouped on runtime and level alone gets instead of a Worker.
    retentions = {bool(getattr(cls, "_st_collect_across_runs", False)) for cls in group}
    if len(retentions) > 1:
        raise SystemExit(
            f"one Worker cannot serve both cross-run retention settings: "
            f"{', '.join(sorted(cls.__name__ for cls in group))} were grouped together, and retention "
            f"decides whether a completed run has already written its diagnostic artifact"
        )
    collect_across_runs = retentions.pop() if retentions else False
    # Prefer the allocated list (dispatcher child mode), fall back to
    # contiguous range starting at args.device (legacy inline path).
    allocated = getattr(args, "device_ids", None)
    if allocated and len(allocated) >= max_devices:
        device_ids = allocated[:max_devices]
    else:
        device_ids = list(range(args.device, args.device + max_devices))
    worker = Worker(
        level=3,
        l2_transport="mailbox",
        device_ids=device_ids,
        num_sub_workers=max_subs,
        platform=args.platform,
        runtime=first_cls._st_runtime,
        enable_sdma=any(_class_wants_sdma(c) for c in group),
        collect_across_runs=collect_across_runs,
        **admission_kwargs,
    )
    # Prepare sub callables per-class to avoid name collisions.
    per_class_sub_handles: dict[type, dict] = {}
    # Also prepare ChipCallables here (before init) so the chip children
    # pre-warm them via _CTRL_PREPARE.
    per_class_chip_handles: dict[type, dict] = {}
    for cls in group:
        cls_sub_handles = {}
        cls_chip_handles = {}
        for entry in cls.CALLABLE.get("callables", []):
            if "callable" in entry:
                handle = worker.register(entry["callable"])
                cls_sub_handles[entry["name"]] = handle
            elif "orchestration" in entry:
                name = entry["name"]
                chip = cls._compile_l3_chip_callable(args.platform, entry)
                handle = worker.register(chip)
                cls_chip_handles[name] = handle
                cls_chip_handles[f"{name}_sig"] = entry["orchestration"].get("signature", [])
        per_class_sub_handles[cls] = cls_sub_handles
        per_class_chip_handles[cls] = cls_chip_handles
    worker.init()
    return worker, per_class_sub_handles, per_class_chip_handles
