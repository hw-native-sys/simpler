# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Tests for CallConfig and ChipWorker state machine."""

import contextlib
import ctypes
import json
import logging
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from _task_interface import (  # pyright: ignore[reportMissingImports]
    CallConfig,
    RuntimeEnv,
    _ChipRunCancelledBeforeLaunch,
    _ChipWorker,
)
from simpler import WorkerSpec
from simpler.buffer import Buffer
from simpler.task_interface import (
    ArgDirection,
    ChipCallable,
    ChipWorker,
    DataType,
    ExecutionContextRefused,
    RunPreparationRefused,
    TaskArgs,
    Tensor,
    TensorArgType,
    TensorTransfer,
)
from simpler.worker import Worker, _Lifecycle

# ============================================================================
# CallConfig tests
# ============================================================================


class TestCallConfig:
    def test_defaults(self):
        config = CallConfig()
        assert config.enable_chip_swimlane == 0
        assert config.enable_dump_args == 0
        assert config.enable_pmu == 0
        assert config.enable_dep_gen is False

    def test_rejects_per_call_thread_count(self):
        config = CallConfig()
        with pytest.raises(AttributeError, match="aicpu_thread_num"):
            config.aicpu_thread_num = 2

    def test_setters(self):
        # enable_chip_swimlane accepts both an int perf_level (0-4) and a Python
        # bool. `True` maps to level 4 (preserves the pre-perf_level "fully on"
        # semantics for legacy callers); explicit ints select a specific level.
        config = CallConfig()
        config.enable_chip_swimlane = True
        assert config.enable_chip_swimlane == 4
        config.enable_chip_swimlane = 2
        assert config.enable_chip_swimlane == 2
        config.enable_chip_swimlane = False
        assert config.enable_chip_swimlane == 0
        # enable_dump_args is likewise a level (0=off, 1=partial, 2=hybrid,
        # 3=full): `True` maps to level 1 (partial), explicit ints
        # select the level.
        config.enable_dump_args = True
        assert config.enable_dump_args == 1
        config.enable_dump_args = 2
        assert config.enable_dump_args == 2
        config.enable_dump_args = 3
        assert config.enable_dump_args == 3
        config.enable_dump_args = False
        assert config.enable_dump_args == 0

    def test_diagnostics_subfeatures_are_parallel(self):
        # Guard against drift: the four diagnostics sub-features under the
        # profiling umbrella must all round-trip through the nanobind surface.
        config = CallConfig()
        config.enable_chip_swimlane = True
        config.enable_dump_args = True
        config.enable_pmu = 2
        config.enable_dep_gen = True
        assert config.enable_chip_swimlane == 4
        assert config.enable_dump_args == 1
        assert config.enable_pmu == 2
        assert config.enable_dep_gen is True
        r = repr(config)
        assert "enable_chip_swimlane=4" in r
        assert "enable_dump_args=1" in r
        assert "enable_pmu=2" in r
        assert "enable_dep_gen=True" in r

    def test_repr(self):
        config = CallConfig()
        r = repr(config)
        assert "enable_chip_swimlane=0" in r
        assert "ring_heap" not in r

    def test_rejects_per_call_capacities(self):
        with pytest.raises(AttributeError, match="runtime_env"):
            CallConfig().runtime_env = RuntimeEnv()


class TestRuntimeEnv:
    def test_runtime_env_defaults_and_roundtrip(self):
        env = RuntimeEnv()
        # Each resource reads back as a 4-entry list; unset = all zeros.
        assert env.ring_task_window == [0, 0, 0, 0]
        assert env.ring_heap == [0, 0, 0, 0]
        assert env.ring_dep_pool == [0, 0, 0, 0]
        # A scalar broadcasts to every ring...
        env.ring_task_window = 64
        assert env.ring_task_window == [64, 64, 64, 64]
        # ...a list sizes each scope-depth ring independently.
        env.ring_task_window = [16, 32, 128, 256]
        env.ring_heap = [
            10 * 1024 * 1024,
            64 * 1024 * 1024,
            1536 * 1024 * 1024,
            4 * 1024 * 1024 * 1024,
        ]
        env.ring_dep_pool = [64, 128, 256, 512]
        assert env.ring_task_window == [16, 32, 128, 256]
        assert env.ring_heap == [
            10 * 1024 * 1024,
            64 * 1024 * 1024,
            1536 * 1024 * 1024,
            4 * 1024 * 1024 * 1024,
        ]
        assert env.ring_dep_pool == [64, 128, 256, 512]
        env.validate()
        r = repr(env)
        assert "ring_task_window=[16, 32, 128, 256]" in r
        assert "ring_dep_pool=[64, 128, 256, 512]" in r

    def test_runtime_env_copy_owns_its_arrays(self):
        env = RuntimeEnv(ring_task_window=64, ring_heap=[1024, 2048, 3072, 4096], ring_dep_pool=128)
        snapshot = RuntimeEnv(env)
        env.ring_task_window = 128
        env.ring_heap = 8192
        env.ring_dep_pool = 256
        assert snapshot.ring_task_window == [64] * 4
        assert snapshot.ring_heap == [1024, 2048, 3072, 4096]
        assert snapshot.ring_dep_pool == [128] * 4

    @pytest.mark.parametrize("mode", ["group", "independent"])
    def test_worker_rejects_calendar_placement_option(self, mode):
        with pytest.raises(TypeError, match="calendar_phase_selection"):
            Worker(
                WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)]),
                platform="a5",
                runtime="host_build_graph",
                calendar_phase_selection=mode,
            )

    def test_worker_rejects_invalid_capacity_before_startup(self):
        worker = Worker(WorkerSpec(2, device_id=0))
        try:
            with pytest.raises(ValueError):
                worker.init(runtime_env=RuntimeEnv(ring_task_window=3))
            assert worker._lifecycle is _Lifecycle.NEW
        finally:
            worker.close()

    def test_runtime_env_per_ring_length_validation(self):
        env = RuntimeEnv()
        with pytest.raises(ValueError):
            env.ring_task_window = [16, 32, 64]  # must be exactly 4 entries

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("ring_task_window", 3),  # below min 4
            ("ring_task_window", 48),  # not a power of 2
            ("ring_heap", 512),  # below min 1024
            ("ring_dep_pool", 3),  # below min 4
            ("ring_dep_pool", 2**31),  # above INT32_MAX
        ],
    )
    def test_runtime_env_validate_rejects(self, field, value):
        env = RuntimeEnv()
        setattr(env, field, value)
        with pytest.raises(ValueError):
            env.validate()

    def test_runtime_env_per_ring_validate_rejects(self):
        env = RuntimeEnv()
        env.ring_task_window = [16, 32, 48, 64]  # 48 not a power of 2
        with pytest.raises(ValueError):
            env.validate()

        env = RuntimeEnv()
        env.ring_heap = [1024, 512, 2048, 4096]  # 512 below min 1024
        with pytest.raises(ValueError):
            env.validate()

        env = RuntimeEnv()
        env.ring_dep_pool = [4, 8, 2**31, 16]  # 2**31 above INT32_MAX
        with pytest.raises(ValueError):
            env.validate()


# ============================================================================
# ChipWorker state machine tests
# ============================================================================


_KERNEL_LIFECYCLE_SYMBOLS = (
    "simpler_kernel_mode_init",
    "simpler_kernel_mode_prepare_callable",
)


@pytest.fixture(scope="module")
def kernel_symbol_runtime(tmp_path_factory):
    """Build real DSOs with a selectable export surface and lifecycle faults."""
    compiler = shutil.which("c++") or shutil.which("g++")
    assert compiler is not None, "kernel symbol tests require a C++ compiler"
    build_dir = tmp_path_factory.mktemp("kernel_symbol_runtime")
    worker_headers = Path(__file__).resolve().parents[3] / "src" / "common" / "worker"
    unused_symbols = """
        device_malloc_ctx device_free_ctx device_free_caller_buffer_ctx
        device_borrow_caller_buffers_ctx device_release_caller_buffers_ctx
        committed_device_memory_ctx device_memory_info_ctx
        copy_to_device_ctx copy_from_device_ctx simpler_register_callable simpler_run
        simpler_prepare_run simpler_launch_run simpler_launch_run_joined simpler_poll_run simpler_wait_run
        simpler_wait_run_completion simpler_progress_run_observation
        simpler_finalize_run simpler_finalize_run_with_detail
        supports_concurrent_native_prepare_ctx supports_joined_native_launch_ctx
        get_arena_bank_gm_heap_base_ctx get_retained_temp_addr_ctx
        simpler_unregister_callable get_aicpu_dlopen_count get_host_dlopen_count get_run_stream_set_create_count
        ensure_acl_ready_ctx create_comm_stream_ctx destroy_comm_stream_ctx comm_init comm_alloc_windows
        comm_get_local_window_base comm_get_window_size comm_derive_context comm_alloc_domain_windows
        comm_release_domain_windows comm_abort_domain_windows comm_global_domain_prepare comm_global_domain_import
        comm_global_domain_release comm_global_domain_unmap comm_barrier comm_destroy
    """.split()
    cache = {}
    next_library_id = 0

    def build(  # noqa: PLR0913 -- independently selectable native lifecycle faults
        *,
        missing=(),
        init_result=0,
        finalize_failures=0,
        borrowed=False,
        memory=False,
        early_failure=None,
        lifecycle_log=None,
        workspace=False,
        init_gate=False,
        unproven_cleanup=False,
        init_error=None,
        progress=False,
        reported_sets=2,
        shared_storage=False,
        comm_admission=False,
        calendar_host_contract=None,
    ):
        nonlocal next_library_id
        key = (
            missing,
            init_result,
            finalize_failures,
            borrowed,
            memory,
            early_failure,
            lifecycle_log,
            workspace,
            init_gate,
            unproven_cleanup,
            reported_sets,
            init_error,
            progress,
            shared_storage,
            comm_admission,
            calendar_host_contract,
        )
        # Fault scripts retain their consumed failure budget in the loaded DSO.
        if finalize_failures == 0 and not init_gate and key in cache:
            return cache[key]
        source = build_dir / f"runtime_{next_library_id}.cpp"
        next_library_id += 1
        sentinels = source.with_suffix(".sentinels.cpp")
        library = source.with_suffix(".so")
        size = (
            "kNativeRunPrepareReleaseBytes - 1"
            if early_failure == "size"
            else ("sizeof(NativeRunDescriptor) + 24" if progress else "kNativeRunPrepareReleaseBytes")
        )
        alignment = "3 * alignof(uint64_t)" if early_failure == "alignment" else "alignof(uint64_t)"
        releasable = (
            "0" if early_failure == "grant_cleanup" else "(context->initialized == 0 || context->cleanup_proven)"
        )
        source.write_text(
            '#include "runtime_c_api.h"\n'
            '#include "native_run_storage_tag.h"\n'
            "#include <cstdlib>\n"
            "#include <cstdio>\n"
            "#include <memory>\n"
            "#include <atomic>\n"
            "#include <condition_variable>\n"
            "#include <chrono>\n"
            "#include <mutex>\n"
            f"static const char *lifecycle_log = {json.dumps(str(lifecycle_log)) if lifecycle_log else 'nullptr'};\n"
            "static void record(const char *event) {\n"
            "    if (!lifecycle_log) return;\n"
            '    FILE *file = std::fopen(lifecycle_log, "a");\n'
            "    if (!file) std::abort();\n"
            '    std::fprintf(file, "%s\\n", event);\n'
            "    std::fclose(file);\n"
            "}\n"
            "static std::atomic<int> live_contexts{0}, creates{0}, program_inits{0};\n"
            'extern "C" int test_creates() { return creates; }\n'
            'extern "C" int test_program_inits() { return program_inits; }\n'
            f"static bool gate_init = {'true' if init_gate else 'false'};\n"
            "static bool init_entered = false, init_released = false;\n"
            "static std::mutex init_mutex;\n"
            "static std::condition_variable init_changed;\n"
            'extern "C" int test_wait_init() {\n'
            "    std::unique_lock<std::mutex> lock(init_mutex);\n"
            "    return init_changed.wait_for(lock, std::chrono::seconds(5), [] { return init_entered; });\n"
            "}\n"
            'extern "C" void test_release_init() {\n'
            "    std::lock_guard<std::mutex> lock(init_mutex); init_released = true; init_changed.notify_all();\n"
            "}\n"
            "static void enter_init() {\n"
            "    std::unique_lock<std::mutex> lock(init_mutex);\n"
            "    if (!gate_init) return;\n"
            "    gate_init = false; init_entered = true; init_changed.notify_all();\n"
            "    init_changed.wait(lock, [] { return init_released; });\n"
            "}\n"
            "static int destroys = 0, closes = 0, borrowed_inits = 0, validation = 0;\n"
            'extern "C" int test_destroys() { return destroys; }\n'
            'extern "C" int test_closes() { return closes; }\n'
            'extern "C" int test_borrowed_inits() { return borrowed_inits; }\n'
            'extern "C" void test_validation(int rc) { validation = rc; }\n'
            "static int live_scratch = 0, live_progress_runs = 0;\n"
            "struct Scratch {\n"
            '    Scratch() { ++live_scratch; record("scratch-created"); }\n'
            '    ~Scratch() { --live_scratch; record("scratch-destroyed"); }\n'
            "};\n"
            "struct Context { uint64_t initialized = 0, workspace_limit = 0; std::shared_ptr<void> scratch; "
            "bool cleanup_proven = false; };\n"
            "struct ContextLeakCheck {\n"
            "    ~ContextLeakCheck() {\n"
            "        if (live_contexts != 0 || live_scratch != 0) std::abort();\n"
            '        record("runtime-unloaded");\n'
            "    }\n"
            "};\n"
            "static ContextLeakCheck context_leak_check;\n"
            "struct SimplerHostLogState;\n"
            'extern "C" int simpler_host_log_bind_state(SimplerHostLogState *) { return 0; }\n'
            # ChipWorker binds the process's device-fault monitor into every
            # host runtime it loads, and does so strictly: a module that does
            # not export the setter is a stale build, not an opt-out. This stub
            # accepts the pointer and ignores it, as it does the log state.
            'extern "C" void simpler_bind_device_fault_monitor(void *) {}\n'
            "DeviceContextHandle create_device_context() { ++creates; ++live_contexts; return new Context; }\n"
            "void destroy_device_context(DeviceContextHandle ctx) {\n"
            "    ++destroys; --live_contexts; delete static_cast<Context *>(ctx);\n"
            '    record("context-destroyed");\n'
            "}\n"
            f"static int finalize_failures = {finalize_failures};\n"
            + (
                'extern "C" int simpler_execution_environment_releasable_ctx(DeviceContextHandle ctx) {\n'
                "    auto *context = static_cast<Context *>(ctx);\n"
                f"    return {releasable};\n"
                "}\n"
                if "simpler_execution_environment_releasable_ctx" not in missing
                else ""
            )
            + ('extern "C" void test_progress_record_owner_close();\n' if progress else "")
            + "int finalize_device(DeviceContextHandle ctx) {\n"
            "    ++closes;\n"
            "    if (finalize_failures > 0) { --finalize_failures; return -77; }\n"
            + ("    test_progress_record_owner_close();\n" if progress else "")
            + "    live_progress_runs = 0;\n"
            f"    static_cast<Context *>(ctx)->cleanup_proven = {'false' if unproven_cleanup else 'true'};\n"
            "    return 0;\n"
            "}\n"
            f"size_t get_runtime_size() {{ return {size}; }}\n"
            f"size_t get_runtime_alignment() {{ return {alignment}; }}\n"
            "const PipelineContract *get_pipeline_contract() {\n"
            "    static const PipelineContract contract{2, "
            f"{reported_sets if progress else 1}, {{\n"
            "        {PTO_PIPELINE_AICPU_STREAM, PTO_PIPELINE_EXEC_HANDLE, 0},\n"
            "        {PTO_PIPELINE_AICORE_STREAM, PTO_PIPELINE_EXEC_HANDLE, 0}}};\n"
            "    return &contract;\n"
            "}\n"
            "int simpler_init(DeviceContextHandle ctx, int, const uint8_t *, size_t, const uint8_t *, size_t,\n"
            "                 const uint8_t *, size_t, const RuntimeEnv *, const void *, uint64_t) {\n"
            "    auto *context = static_cast<Context *>(ctx);\n"
            "    ++program_inits; enter_init();\n"
            "    context->initialized = 1;\n"
            "    context->scratch = std::make_shared<Scratch>();\n"
            f"    return {init_result};\n"
            "}\n"
            + (
                f'extern "C" uint32_t simpler_a5_calendar_host_contract_version(void) {{\n'
                f"    return {int(calendar_host_contract)}U;\n}}\n"
                if calendar_host_contract is not None
                else ""
            ),
            encoding="utf-8",
        )
        if workspace:
            with source.open("a", encoding="utf-8") as output:
                output.write(
                    "int simpler_set_workspace_budget_ctx(DeviceContextHandle ctx, uint64_t limit) {\n"
                    "    if (static_cast<Context *>(ctx)->initialized != 0) std::abort();\n"
                    "    static_cast<Context *>(ctx)->workspace_limit = limit; return 0;\n"
                    "}\n"
                    "int simpler_get_workspace_report_ctx(DeviceContextHandle ctx, "
                    "SimplerWorkspaceReport *out, size_t) {\n"
                    "    const auto workspace_limit = static_cast<Context *>(ctx)->workspace_limit;\n"
                    "    *out = {}; out->schema = WORKSPACE_REPORT_SCHEMA;\n"
                    "    out->budget_enforced = workspace_limit != 0; out->limit_bytes = workspace_limit;\n"
                    "    out->blocks_published = 1; out->live_blocked = live_progress_runs; return 0;\n"
                    "}\n"
                )
        if early_failure in ("grant", "grant_cleanup"):
            with source.open("a", encoding="utf-8") as output:
                output.write("int simpler_set_run_resource_grant_ctx(DeviceContextHandle, uint32_t) { return -89; }\n")
        if borrowed:
            with source.open("a", encoding="utf-8") as output:
                output.write(
                    "int simpler_kernel_mode_init(DeviceContextHandle ctx, int, const uint8_t *, size_t, "
                    "const uint8_t *, size_t, const uint8_t *, size_t, const RuntimeEnv *cfg, uint64_t generation) {\n"
                    "    auto *context = static_cast<Context *>(ctx);\n"
                    "    enter_init();\n"
                    "    if (cfg == nullptr || generation == 0 || context->initialized != 0) std::abort();\n"
                    f"    ++borrowed_inits; context->initialized = {0 if init_result == -1001 else 2};\n"
                    f"    return {init_result};\n"
                    "}\n"
                    "int simpler_validate_execution_context(DeviceContextHandle) { return validation; }\n"
                    "static int registrations = 0, unregistrations = 0;\n"
                    'extern "C" int test_registrations() { return registrations; }\n'
                    'extern "C" int test_unregistrations() { return unregistrations; }\n'
                    "int simpler_register_callable(DeviceContextHandle, int32_t, const void *) {\n"
                    "    ++registrations; return validation;\n"
                    "}\n"
                    "int simpler_unregister_callable(DeviceContextHandle, int32_t) {\n"
                    "    ++unregistrations; return validation;\n"
                    "}\n"
                    "static int caller_validation = 0;\n"
                    'extern "C" void test_caller_validation(int rc) { caller_validation = rc; }\n'
                    "int simpler_validate_caller_stream(DeviceContextHandle, void *) { return caller_validation; }\n"
                    "int simpler_launch_run_on_stream(DeviceContextHandle, RuntimeHandle, void *, RuntimeHandle) "
                    "{ std::abort(); }\n"
                )

        memory_symbols = {
            "device_malloc_ctx",
            "device_free_ctx",
            "device_free_caller_buffer_ctx",
            "copy_to_device_ctx",
            "copy_from_device_ctx",
            "device_memory_info_ctx",
        }
        if "simpler_get_init_error_ctx" not in missing:
            with source.open("a", encoding="utf-8") as output:
                output.write(
                    'extern "C" const char *simpler_get_init_error_ctx(DeviceContextHandle ctx) {\n'
                    "    if (ctx == nullptr) std::abort();\n"
                    + ('    record("init-error-read");\n' if init_error is not None else "")
                    + f"    return {json.dumps(init_error) if init_error is not None else 'nullptr'};\n"
                    + "}\n"
                )
        if memory:
            with source.open("a", encoding="utf-8") as output:
                output.write(
                    "#include <cstring>\n"
                    "static int memory_calls = 0, allocated = 0;\n"
                    "static unsigned char backing[64][64];\n"
                    'extern "C" int test_memory_calls() { return memory_calls; }\n'
                    "void *device_malloc_ctx(DeviceContextHandle, size_t bytes) {\n"
                    "    ++memory_calls; if (bytes > 64 || allocated == 64) std::abort();\n"
                    "    return backing[allocated++];\n"
                    "}\n"
                    "void device_free_ctx(DeviceContextHandle, void *) { ++memory_calls; }\n"
                    "int device_free_caller_buffer_ctx(DeviceContextHandle, void *) { ++memory_calls; return 0; }\n"
                    "int copy_to_device_ctx(DeviceContextHandle, void *dst, const void *src, size_t bytes) {\n"
                    "    ++memory_calls; std::memcpy(dst, src, bytes); return 0;\n"
                    "}\n"
                    "int copy_from_device_ctx(DeviceContextHandle, void *dst, const void *src, size_t bytes) {\n"
                    "    ++memory_calls; std::memcpy(dst, src, bytes); return 0;\n"
                    "}\n"
                    "int device_memory_info_ctx(DeviceContextHandle, DeviceMemoryInfo *info) {\n"
                    "    ++memory_calls; *info = {}; return 0;\n"
                    "}\n"
                    "int simpler_flush_diagnostics_ctx(DeviceContextHandle, int32_t, char *, size_t) {\n"
                    "    ++memory_calls; return 0;\n"
                    "}\n"
                )

        progress_symbols = {
            "simpler_prepare_run",
            "simpler_launch_run",
            "simpler_launch_run_joined",
            "simpler_poll_run",
            "simpler_wait_run",
            "simpler_wait_run_completion",
            "simpler_progress_run_observation",
            "simpler_finalize_run",
            "simpler_finalize_run_with_detail",
            "supports_concurrent_native_prepare_ctx",
            "supports_joined_native_launch_ctx",
            "get_run_stream_set_create_count",
            "get_aicpu_dlopen_count",
            "get_host_dlopen_count",
            "device_borrow_caller_buffers_ctx",
            "device_release_caller_buffers_ctx",
        }
        if progress:
            with source.open("a", encoding="utf-8") as output:
                output.write(
                    textwrap.dedent(r"""
                    #include "task_args.h"
                    #include <sys/mman.h>
                    #include <unistd.h>
                    #include <new>
                    #include <thread>
                    // Shared lock-free words survive the real Worker's fork on both
                    // supported host OSes, without a process-shared pthread extension.
                    struct SharedProgress {
                        int values[48];
                        bool echo_inputs = false;
                        bool refuse_allocation = false;
                        bool declined_overlap = false;
                        std::atomic<int> live_inputs{0};
                    };
                    static_assert(__atomic_always_lock_free(sizeof(int), nullptr));
                    static SharedProgress *progress;
                    extern "C" int test_progress_init() {
                        void *memory = mmap(nullptr, sizeof(SharedProgress), PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_ANONYMOUS, -1, 0);
                        if (memory == MAP_FAILED) return -1;
                        progress = new (memory) SharedProgress{};
                        return 0;
                    }
                    extern "C" void test_progress_set(int index, int value) {
                        __atomic_store_n(&progress->values[index], value, __ATOMIC_RELEASE);
                        if (index == 3 && value)
                            __atomic_store_n(&progress->values[16], value, __ATOMIC_RELEASE);
                    }
                    static int increment(int index) {
                        return __atomic_add_fetch(&progress->values[index], 1, __ATOMIC_ACQ_REL);
                    }
                    extern "C" void test_progress_record_owner_close() {
                        if (progress != nullptr) increment(44);
                    }
                    extern "C" int test_progress_get(int index) {
                        return __atomic_load_n(&progress->values[index], __ATOMIC_ACQUIRE);
                    }
                    extern "C" int test_progress_wait(int index, int target, int milliseconds) {
                        const auto deadline = std::chrono::steady_clock::now()
                            + std::chrono::milliseconds(milliseconds);
                        while (test_progress_get(index) < target) {
                            if (std::chrono::steady_clock::now() >= deadline) return 0;
                            std::this_thread::yield();
                        }
                        return 1;
                    }
                    struct ProgressRun {
                        uint64_t magic;
                        NativeRunDescriptor descriptor;
                        int ordinal;
                        bool observation_started = false;
                    };
                    static_assert(sizeof(ProgressRun) <= sizeof(NativeRunDescriptor) + 24);
                    extern "C" void test_echo_inputs(int refuse_allocation) {
                        progress->echo_inputs = true;
                        progress->refuse_allocation = refuse_allocation;
                    }
                    extern "C" int test_declined_overlap() { return progress->declined_overlap; }
                    extern "C" int test_live_inputs() { return progress->live_inputs; }
                    int simpler_allocate_program_input(DeviceContextHandle, size_t bytes, size_t alignment,
                                                       std::shared_ptr<void> *out) {
                        if (progress->refuse_allocation) return -94;
                        void *memory = nullptr;
                        if (posix_memalign(&memory, alignment, bytes)) return -95;
                        ++progress->live_inputs;
                        *out = {memory, [](void *p) { --progress->live_inputs; std::free(p); }};
                        return 0;
                    }
                    int simpler_prepare_run(DeviceContextHandle ctx, RuntimeHandle storage, int32_t, const void *raw,
                                            const CallConfig *, const NativeRunDescriptor *descriptor) {
                        if (progress->echo_inputs) {
                            // Decline one overlapping prepare before reading any tensor.
                            if (live_progress_runs != 0 && !progress->declined_overlap) {
                                progress->declined_overlap = true;
                                publish_released_preparation(storage, ctx);
                                return PTO_RUNTIME_ERR_PREPARED_INCOMPATIBLE;
                            }
                            const auto &args = *static_cast<const ChipStorageTaskArgs *>(raw);
                            const auto last = args.tensor_count() - 1;
                            const auto *inputs = descriptor->program_inputs;
                            if (inputs && inputs[last]) {
                                publish_released_preparation(storage, ctx);
                                return -93;
                            }
                            auto *out = reinterpret_cast<int32_t *>(args.tensor(last).buffer.addr);
                            for (int i = 0; i < last; ++i) {
                                const auto &tensor = args.tensor(i);
                                const void *src = inputs && inputs[i] ? inputs[i]
                                    : reinterpret_cast<const void *>(tensor.buffer.addr);
                                std::memcpy(out + i, src, sizeof(int32_t));
                            }
                        }
                        auto *run = new (storage) ProgressRun{UINT64_C(0x534d504c52554e31), *descriptor, increment(0)};
                        test_progress_set(5, static_cast<int>(getpid()));
                        ++live_progress_runs;
                        if (run->ordinal == 2 && test_progress_get(26)) {
                            test_progress_set(27, 1);
                            if (!test_progress_wait(28, 1, 10000)) return -91;
                        }
                        return run->ordinal > 0 ? 0 : -1;
                    }
                    int simpler_launch_run(DeviceContextHandle, RuntimeHandle storage) {
                        auto *run = static_cast<ProgressRun *>(storage);
                        if (const int refusal = test_progress_get(7)) return refusal;
                        if (run->ordinal == 1 && test_progress_get(46) && !test_progress_wait(47, 1, 10000))
                            return -93;
                        if (run->descriptor.accepted_state)
                            __atomic_store_n(run->descriptor.accepted_state,
                                run->descriptor.accepted_value, __ATOMIC_RELEASE);
                        // Model an early device write, independent of the later stream verdict.
                        if (run->ordinal <= 2) test_progress_set(20 + run->ordinal, 1000 + run->ordinal);
                        increment(1);
                        return 0;
                    }
                    int simpler_launch_run_joined(DeviceContextHandle ctx, RuntimeHandle storage, RuntimeHandle) {
                        increment(40);
                        return simpler_launch_run(ctx, storage);
                    }
                    int simpler_poll_run(DeviceContextHandle, RuntimeHandle storage) {
                        auto *run = static_cast<ProgressRun *>(storage);
                        if (run->ordinal == 1 && test_progress_get(29) && test_progress_get(9)) {
                            test_progress_set(30, 1);
                            if (!test_progress_wait(31, 1, 10000)) return -92;
                        }
                        const bool complete = test_progress_get(3) || test_progress_get(8 + run->ordinal);
                        if (complete) increment(37);
                        return complete ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_NOT_READY;
                    }
                    int simpler_progress_run_observation(
                        DeviceContextHandle ctx, RuntimeHandle storage, int *complete) {
                        if (complete == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
                        *complete = 0;
                        auto *run = static_cast<ProgressRun *>(storage);
                        if (!run->observation_started) {
                            run->observation_started = true;
                            increment(38);
                        }
                        const int rc = simpler_poll_run(ctx, storage);
                        if (rc == SIMPLER_NATIVE_RUN_POLL_COMPLETE) {
                            *complete = 1;
                            return 0;
                        }
                        if (rc != SIMPLER_NATIVE_RUN_POLL_NOT_READY) return rc;
                        return run->ordinal == 1 ? test_progress_get(39) : 0;
                    }
                    int simpler_wait_run_completion(DeviceContextHandle, RuntimeHandle storage) {
                        auto *run = static_cast<ProgressRun *>(storage);
                        increment(6);
                        if (const int error = test_progress_get(32)) return error;
                        const bool complete = test_progress_get(8 + run->ordinal) || test_progress_wait(3, 1, 10000);
                        if (complete) increment(37);
                        return complete ? 0 : -88;
                    }
                    int simpler_wait_run(DeviceContextHandle, RuntimeHandle storage) {
                        auto *run = static_cast<ProgressRun *>(storage);
                        increment(2);
                        if (run->ordinal == 1 && !test_progress_wait(16, 1, 10000)) return -89;
                        if (test_progress_get(41) && !test_progress_get(3) &&
                            !test_progress_get(8 + run->ordinal)) {
                            increment(42);
                            return SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
                        }
                        const int result = test_progress_get(12) == 2 && run->ordinal == 2
                            ? test_progress_get(24)
                            : (test_progress_get(12)
                                ? __atomic_exchange_n(&progress->values[18], 0, __ATOMIC_ACQ_REL)
                                : test_progress_get(18));
                        if (test_progress_get(12)) {
                            test_progress_set(12 + run->ordinal, increment(15));
                            test_progress_set(run->ordinal == 1 ? 17 : 19, result);
                        }
                        return result;
                    }
                    int simpler_finalize_run_with_detail(
                        DeviceContextHandle, RuntimeHandle storage, char *, size_t) {
                        increment(4);
                        if (const int error = test_progress_get(33)) return error;
                        *static_cast<uint64_t *>(storage) = 0;
                        increment(45);
                        --live_progress_runs;
                        return 0;
                    }
                    int simpler_finalize_run(DeviceContextHandle ctx, RuntimeHandle storage) {
                        return simpler_finalize_run_with_detail(ctx, storage, nullptr, 0);
                    }
                    int device_borrow_caller_buffers_ctx(DeviceContextHandle, const CallerBufferSpan *,
                                                        uint32_t count, uint64_t) {
                        if (count != 0 && !test_progress_get(32) && !test_progress_get(18) && !test_progress_get(3))
                            std::abort();
                        test_progress_set(36, static_cast<int>(count));
                        return 0;
                    }
                    void device_release_caller_buffers_ctx(DeviceContextHandle, uint64_t, int keep) {
                        if (keep && !test_progress_get(32)) std::abort();
                        test_progress_set(35, keep);
                        if (keep) increment(43);
                    }
                    int supports_concurrent_native_prepare_ctx(DeviceContextHandle) { return 1; }
                    int supports_joined_native_launch_ctx(DeviceContextHandle) { return 1; }
                    size_t get_run_stream_set_create_count(DeviceContextHandle) { return 2; }
                    size_t get_aicpu_dlopen_count(DeviceContextHandle) { return 0; }
                    size_t get_host_dlopen_count(DeviceContextHandle) { return 0; }
                    """)
                )

        if shared_storage and borrowed:
            with source.open("a", encoding="utf-8") as output:
                output.write(
                    textwrap.dedent("""
                    #include "native_storage.h"
                    #include <csignal>
                    #include <unistd.h>
                    static int references, refusal, interrupt_at;
                    extern "C" void test_interrupt(int point) { interrupt_at = point; }
                    static void interrupt_once(int point) {
                        if (interrupt_at == point) {
                            interrupt_at = 0;
                            std::raise(SIGINT);
                        }
                    }
                    static void *owner;
                    static CallerStorageReleaseFn drop;
                    static void *address;
                    extern "C" int test_references() { return references; }
                    extern "C" void test_refuse(int value) { refusal = value; }
                    extern "C" void *test_storage(int generation, int device) {
                        static SimplerNativeStorage storage;
                        storage = {0x8000, 64, static_cast<uint64_t>(getpid()),
                                   static_cast<uint64_t>(generation), device, &references,
                                   [](void *p) noexcept { ++*static_cast<int *>(p); },
                                   [](void *p) noexcept { --*static_cast<int *>(p); }};
                        return &storage;
                    }
                    int device_adopt_caller_buffer_ctx(DeviceContextHandle, void *base, size_t logical,
                            size_t physical, CallerStorageReleaseFn release, void *value) {
                        const bool capsule = logical == 64 && physical == 64 &&
                                             base == reinterpret_cast<void *>(0x8000);
                        const bool vmm = logical == 4096 && physical == 2097152 &&
                                         base == reinterpret_cast<void *>(0x100000);
                        if (refusal || owner || !(capsule || vmm)) return -79;
                        address = base; drop = release; owner = value;
                        interrupt_once(1);
                        if (interrupt_at == 3) {
                            refusal = 1;
                            interrupt_once(3);
                        }
                        return 0;
                    }
                    int device_free_caller_buffer_ctx(DeviceContextHandle, void *base) {
                        if (refusal == 2) return -79;
                        if (refusal || !owner || base != address) return PTO_RUNTIME_ERR_INVALID_STATE;
                        int status = drop(owner, base);
                        if (status == 0) owner = nullptr;
                        interrupt_once(2);
                        return status;
                    }
                """)
                )
        elif shared_storage:
            with source.open("a", encoding="utf-8") as output:
                output.write(
                    "int device_adopt_caller_buffer_ctx(DeviceContextHandle, void *, size_t, size_t, "
                    "CallerStorageReleaseFn, void *) { return -79; }\n"
                )

        comm_symbols = {
            "ensure_acl_ready_ctx",
            "create_comm_stream_ctx",
            "destroy_comm_stream_ctx",
            "comm_init",
            "comm_release_domain_windows",
            "comm_alloc_domain_windows",
            "comm_barrier",
            "comm_destroy",
        }
        if comm_admission:
            with source.open("a", encoding="utf-8") as output:
                output.write(
                    textwrap.dedent("""
                    #include "../platform_comm/comm.h"
                    int device_register_domain_owner_ctx(
                        DeviceContextHandle, uint64_t, uint64_t, const CallerBufferSpan *, uint32_t) {
                        std::abort();
                    }
                    int device_domain_owner_registered_ctx(DeviceContextHandle, uint64_t, uint64_t) { return 0; }
                    int device_begin_domain_release_ctx(DeviceContextHandle, uint64_t, uint64_t) { std::abort(); }
                    int device_finish_domain_release_ctx(DeviceContextHandle, uint64_t, uint64_t, int) {
                        std::abort();
                    }
                    int device_begin_domain_session_release_ctx(DeviceContextHandle, uint64_t) { return 0; }
                    int device_finish_domain_session_release_ctx(DeviceContextHandle, uint64_t, int) { return 0; }
                    extern "C" int comm_query_domain_allocation(
                        CommHandle, uint64_t, CommAllocationSpan *, size_t, size_t *) { std::abort(); }
                    extern "C" int ensure_acl_ready_ctx(void *, int) { return 0; }
                    extern "C" void *create_comm_stream_ctx(void *) { return reinterpret_cast<void *>(2); }
                    extern "C" int destroy_comm_stream_ctx(void *, void *) { return 0; }
                    extern "C" CommHandle comm_init(int, int, void *, const char *) {
                        return reinterpret_cast<CommHandle>(1);
                    }
                    extern "C" int comm_release_domain_windows(CommHandle, uint64_t, size_t, uint32_t) {
                        record("marker-unlink-failed"); return -1;
                    }
                    extern "C" int comm_alloc_domain_windows(
                        CommHandle, uint64_t, const uint32_t *, size_t, uint32_t, size_t, uint32_t,
                        uint64_t *, uint64_t *, size_t *, const CommWorkspaceConfig *) {
                        return COMM_DOMAIN_ADMISSION_STOPPED;
                    }
                    extern "C" int comm_barrier(CommHandle) { return COMM_RECLAMATION_UNCONFIRMED; }
                    extern "C" int comm_destroy(CommHandle) { record("comm-destroyed"); return 0; }
                """)
                )

        gate_stubs = {
            "supports_execution_gate_ctx": "int supports_execution_gate_ctx(DeviceContextHandle) { return 0; }",
            "simpler_enqueue_run_held": (
                "int simpler_enqueue_run_held(DeviceContextHandle, RuntimeHandle, RuntimeHandle) "
                "{ return PTO_RUNTIME_ERR_UNSUPPORTED; }"
            ),
            "simpler_release_execution_gate": (
                "int simpler_release_execution_gate(DeviceContextHandle, RuntimeHandle, uint32_t) "
                "{ return PTO_RUNTIME_ERR_UNSUPPORTED; }"
            ),
        }
        with source.open("a", encoding="utf-8") as output:
            output.write("\n".join(code for name, code in gate_stubs.items() if name not in missing) + "\n")

        # These symbols are only resolved during init; any invocation is a test failure.
        # A separate TU keeps the sentinels independent of the C ABI parameter lists.
        sentinels.write_text(
            "#include <cstdlib>\n#include <cstdio>\n"
            + "".join(
                f'extern "C" void {symbol}() {{ '
                f'std::fprintf(stderr, "unexpected runtime leaf: {symbol}\\n"); std::abort(); }}\n'
                for symbol in (*unused_symbols, *_KERNEL_LIFECYCLE_SYMBOLS)
                if symbol not in missing
                and not (shared_storage and borrowed and symbol == "device_free_caller_buffer_ctx")
                and not (comm_admission and symbol in comm_symbols)
                and not (memory and symbol in memory_symbols)
                and not (progress and symbol in progress_symbols)
                and not (
                    borrowed
                    and symbol
                    in {"simpler_kernel_mode_init", "simpler_register_callable", "simpler_unregister_callable"}
                )
            ),
            encoding="utf-8",
        )
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-shared",
                "-fPIC",
                "-I",
                str(worker_headers),
                "-I",
                str(worker_headers.parent / "platform/include"),
                "-I",
                str(worker_headers.parent / "task_interface"),
                str(source),
                str(sentinels),
                "-o",
                str(library),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        cache[key] = library
        return library

    return build


@pytest.mark.skipif(sys.platform != "linux", reason="uses LD_PRELOAD to interpose C++ allocations")
def test_leased_submit_translates_unadmitted_allocation_failure(tmp_path, kernel_symbol_runtime):
    source = Path(__file__).resolve().parents[1] / "cpp/support/chip_run_allocation_fault.cpp"
    library = tmp_path / "libchip_run_allocation_fault.so"
    subprocess.run(["c++", "-std=c++17", "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
    program = """
import ctypes, os, sys
import _task_interface as native

arm = ctypes.CDLL(sys.argv[1]).fail_chip_run_allocation_after
arm.argtypes = [ctypes.c_int]
arm.restype = None
worker = native._ChipWorker()
worker.init(sys.argv[2], os.devnull, os.devnull, "", 0)
args, config = native.ChipStorageTaskArgs(), native.CallConfig()
submit = worker._submit_chip_run_materialized
try:
    # Run state, immutable argument snapshot, then FIFO insertion.
    for fail_after in (0, 1, 2):
        arm(fail_after)
        try:
            submit(0, args, config, 0, 2, 17, 41, 0, 1, False)
        except MemoryError as exc:
            assert type(exc) is native._UnadmittedAllocationError, type(exc)
        else:
            raise AssertionError("leased submission unexpectedly succeeded")
finally:
    arm(-1)
    worker.finalize()
"""
    preload = os.pathsep.join(filter(None, (str(library), os.environ.get("LD_PRELOAD"))))
    result = subprocess.run(
        [sys.executable, "-c", program, str(library), str(kernel_symbol_runtime())],
        env=dict(os.environ, LD_PRELOAD=preload),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture(params=[1, 2], ids=["serial-grant1", "staged-grant2"])
def semantic_terminal_owner(monkeypatch, kernel_symbol_runtime, request):
    """Real forked child and native lane; only the runtime transport is a CPU DSO."""
    import simpler.worker as worker_module  # noqa: PLC0415

    from simpler_setup.runtime_builder import RuntimeBuilder  # noqa: PLC0415

    monkeypatch.setattr(logging.getLogger("simpler"), "level", logging.WARNING)
    runtime = kernel_symbol_runtime(borrowed=True, memory=True, progress=True, reported_sets=request.param)
    control = ctypes.CDLL(str(runtime))
    control.test_progress_init.argtypes = []
    control.test_progress_init.restype = ctypes.c_int
    control.test_progress_set.argtypes = [ctypes.c_int, ctypes.c_int]
    control.test_progress_set.restype = None
    control.test_progress_wait.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    control.test_progress_wait.restype = ctypes.c_int
    control.test_progress_get.argtypes = [ctypes.c_int]
    control.test_progress_get.restype = ctypes.c_int
    assert control.test_progress_init() == 0
    bins = SimpleNamespace(host_path=runtime, aicpu_path=os.devnull, aicore_path=os.devnull)
    monkeypatch.setattr(RuntimeBuilder, "get_binaries", lambda *_: bins)
    depth = request.param
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]),
        transport="mailbox",
        platform="a2a3sim",
        runtime="tensormap_and_ringbuffer",
    )
    target = ChipCallable.build(signature=[], func_name="semantic_terminal_bridge", binary=b"\0", children=[])
    handle = worker.register(target)
    entry = worker.register(lambda orch, args, cfg: orch.submit_next_level(handle, TaskArgs(), worker=0), kind="orch")
    worker.init()

    def entry_state(run_id):
        mapping = worker._chip_shms[0].buf
        assert mapping is not None
        offset = worker_module.MAILBOX_RUN_ENTRY_TABLE_OFFSET
        stride = worker_module.MAILBOX_RUN_ENTRY_STRIDE
        for start in range(offset, len(mapping), stride):
            entry = mapping[start : start + stride]
            try:
                if worker_module._read_run_entry_identity(entry).run_id == run_id:
                    address = worker_module._buffer_field_addr(entry, 0)
                    generation = worker_module._mailbox_load_u64(address + worker_module._OFF_ENTRY_GENERATION)
                    assert generation % 2 == 1, "the parent already reclaimed a supposedly pending entry"
                    return worker_module._mailbox_load_i32(address + worker_module._OFF_ENTRY_STATE)
            finally:
                entry.release()
        pytest.fail("this real child has no entry for the accepted run")

    try:
        assert worker._chip_run_resource_set_counts == [depth]
        yield worker, control, entry, entry_state
    finally:
        control.test_progress_set(16, 1)
        control.test_progress_set(3, 1)
        worker.close()


@pytest.fixture
def l3_progress_owner(monkeypatch, kernel_symbol_runtime, request):
    """Real local parent/child with only the runtime transport replaced by CPU leaves."""
    from simpler_setup.runtime_builder import RuntimeBuilder  # noqa: PLC0415

    monkeypatch.setattr(logging.getLogger("simpler"), "level", logging.WARNING)
    runtime = kernel_symbol_runtime(
        borrowed=True, memory=True, progress=True, reported_sets=getattr(request, "param", 2)
    )
    control = ctypes.CDLL(str(runtime))
    control.test_progress_set.argtypes = [ctypes.c_int, ctypes.c_int]
    control.test_progress_set.restype = None
    control.test_progress_wait.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    control.test_progress_get.argtypes = [ctypes.c_int]
    assert control.test_progress_init() == 0
    bins = SimpleNamespace(host_path=runtime, aicpu_path=os.devnull, aicore_path=os.devnull)
    monkeypatch.setattr(RuntimeBuilder, "get_binaries", lambda *_: bins)
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]),
        transport="mailbox",
        platform="a2a3sim",
        runtime="tensormap_and_ringbuffer",
    )
    target = ChipCallable.build(signature=[], func_name="physical_delivery", binary=b"\0", children=[])
    handle = worker.register(target)
    entry = worker.register(lambda orch, args, cfg: orch.submit_next_level(handle, TaskArgs(), worker=0), kind="orch")
    worker.init()
    try:
        yield worker, control, entry
    finally:
        control.test_progress_set(3, 1)
        worker.close()


@pytest.mark.parametrize("cancel", [False, True])
def test_direct_l2_native_prepare_and_ordered_launch(monkeypatch, kernel_symbol_runtime, cancel):
    from simpler_setup.runtime_builder import RuntimeBuilder  # noqa: PLC0415

    runtime = kernel_symbol_runtime(borrowed=True, memory=True, progress=True)
    control = ctypes.CDLL(str(runtime))
    assert control.test_progress_init() == 0
    binaries = SimpleNamespace(host_path=runtime, aicpu_path=os.devnull, aicore_path=os.devnull)
    monkeypatch.setattr(RuntimeBuilder, "get_binaries", lambda *_: binaries)
    worker = Worker(WorkerSpec(2, device_id=0), platform="a2a3sim", runtime="tensormap_and_ringbuffer")
    handle = worker.register(
        ChipCallable.build(signature=[ArgDirection.IN], func_name="physical_delivery", binary=b"\0", children=[])
    )
    worker.init()

    try:
        source = (ctypes.c_int32 * 1)(7)
        args = TaskArgs()
        args.add_tensor(worker.make_tensor_arg(source, shapes=(1,), dtype=DataType.INT32), TensorArgType.INPUT)
        first, _ = worker._submit_cancellable_l2(handle, args, CallConfig(), cancel_requested=False)
        second, cancel_second = worker._submit_cancellable_l2(
            handle, args, CallConfig(), cancel_requested=False, defer_launch=True
        )
        assert control.test_live_inputs() == 2
        assert second._run_id is not None
        native = worker._chip_run_for(second._run_id)
        assert native is not None
        assert native.preparation_disposition.name == "NATIVE_PREPARED"
        assert control.test_progress_get(0) == 2
        assert control.test_progress_get(1) == 1
        if cancel:
            control.test_progress_set(3, 1)
            first.wait(timeout=5)
            cancel_second()
            native.activate()
            with pytest.raises(_ChipRunCancelledBeforeLaunch, match="peer failed in the same run before launch"):
                second.wait(timeout=5)
            assert not native._owner_recovery_required
            assert not native.launched and control.test_progress_get(1) == 1
            assert not worker._accepted_run_handles
            assert control.test_live_inputs() == 0
            return
        native.activate()
        assert native.launched
        assert control.test_progress_get(1) == 2
        assert control.test_progress_get(40) == 1
        assert control.test_progress_get(37) == 0
        control.test_progress_set(3, 1)
        first.wait(timeout=5)
        second.wait(timeout=5)
        assert control.test_live_inputs() == 0
    finally:
        control.test_progress_set(3, 1)
        worker.close()


@pytest.mark.parametrize("host_alias", [False, True], ids=["h2d", "h2d-and-host"])
@pytest.mark.parametrize("multiple", [False, True], ids=["one", "many"])
def test_program_retried_after_host_input_reuse(monkeypatch, kernel_symbol_runtime, host_alias, multiple):
    from simpler_setup.runtime_builder import RuntimeBuilder  # noqa: PLC0415

    runtime = kernel_symbol_runtime(borrowed=True, memory=True, progress=True)
    control = ctypes.CDLL(str(runtime))
    assert control.test_progress_init() == 0
    binaries = SimpleNamespace(host_path=runtime, aicpu_path=os.devnull, aicore_path=os.devnull)
    monkeypatch.setattr(RuntimeBuilder, "get_binaries", lambda *_: binaries)
    name = "host_build_graph" if host_alias else "tensormap_and_ringbuffer"
    worker = Worker(WorkerSpec(2, device_id=0), platform="a2a3sim", runtime=name)
    count = 1 + host_alias + multiple
    signature = [ArgDirection.IN] * count + [ArgDirection.OUT]
    handle = worker.register(ChipCallable.build(signature=signature, func_name="echo", binary=b"\0", children=[]))
    worker.init()
    try:
        source = (ctypes.c_int32 * 1)(7)
        extra = (ctypes.c_int32 * 1)(17)
        value = worker.make_tensor_arg(source, shapes=(1,), dtype=DataType.INT32)
        outputs = [(ctypes.c_int32 * count)() for _ in range(3)]

        def submit(output):
            args = TaskArgs()
            args.add_tensor(value, TensorArgType.INPUT)
            if multiple:
                args.add_tensor(worker.make_tensor_arg(extra, shapes=(1,), dtype=DataType.INT32), TensorArgType.INPUT)
            if host_alias:
                args.add_tensor(value, TensorArgType.INPUT, transfer=TensorTransfer.NONE)
            dest = worker.make_tensor_arg(output, shapes=(count,), dtype=DataType.INT32)
            args.add_tensor(dest, TensorArgType.OUTPUT_EXISTING)
            return worker.submit(handle, args)

        control.test_echo_inputs(1)
        with pytest.raises(RunPreparationRefused, match="-94"):
            submit(outputs[0])
        assert control.test_progress_get(0) == 0
        assert control.test_live_inputs() == 0
        control.test_echo_inputs(0)
        blocker = submit(outputs[0])
        first = submit(outputs[1])
        assert control.test_declined_overlap()
        assert control.test_progress_get(0) == 1
        source[0], extra[0] = 9, 19
        with pytest.raises(TimeoutError):
            first.wait(0)
        assert control.test_live_inputs() == 2
        control.test_progress_set(3, 1)
        blocker.result(5)
        first.result(5)
        submit(outputs[2]).result(5)
        assert control.test_live_inputs() == 0
        assert list(outputs[1]) == [7] + [17] * multiple + [7] * host_alias
        assert list(outputs[2]) == [9] + [19] * multiple + [9] * host_alias
    finally:
        control.test_progress_set(3, 1)
        worker.close()


class TestChipWorkerKernelSymbols:
    def test_domain_admission_refusal_preserves_base_teardown(self, kernel_symbol_runtime, tmp_path):
        lifecycle_log = tmp_path / "comm-lifecycle.log"
        runtime = kernel_symbol_runtime(comm_admission=True, lifecycle_log=lifecycle_log)
        worker = _ChipWorker()
        try:
            worker.init(str(runtime), os.devnull, os.devnull, "", device_id=0)
            handle = worker.comm_init(0, 1, str(tmp_path / "root.bin"))
            with pytest.raises(RuntimeError, match="comm_release_domain_windows"):
                worker.comm_release_domain_windows(handle, 7, 1, 0)
            with pytest.raises(RuntimeError, match="admission stopped"):
                ownership = ctypes.c_uint64(0)
                worker.comm_alloc_domain_windows(handle, 8, [0], 0, 4096, ctypes.addressof(ownership))
            assert ownership.value == 2
            assert worker.communication_cleanup_confirmed()
            worker.comm_destroy(handle)
            assert "comm-destroyed" in lifecycle_log.read_text().splitlines()
            assert "marker-unlink-failed" in lifecycle_log.read_text().splitlines()
        finally:
            worker.finalize()

    @pytest.mark.parametrize("detail", ["", "actual operator timeout 4294967 us exceeds stream 4000 ms; adjust budget"])
    def test_program_init_failure_reports_context_detail_before_cleanup(self, kernel_symbol_runtime, tmp_path, detail):
        lifecycle_log = tmp_path / "init-error-lifecycle.log"
        runtime = kernel_symbol_runtime(init_result=-1000, init_error=detail, lifecycle_log=lifecycle_log)
        worker = _ChipWorker()
        try:
            with pytest.raises(RuntimeError) as error:
                worker.init(str(runtime), os.devnull, os.devnull, "", device_id=0)
            expected = "simpler_init failed with code -1000" + (f": {detail}" if detail else "")
            assert str(error.value) == expected
            assert not worker.initialized
            assert worker.device_id == -1
            assert lifecycle_log.read_text().splitlines() == [
                "scratch-created",
                "init-error-read",
                "scratch-destroyed",
                "context-destroyed",
                "runtime-unloaded",
            ]
            worker.init(str(kernel_symbol_runtime()), os.devnull, os.devnull, "", device_id=0)
            assert worker.initialized
        finally:
            worker.finalize()

    def test_failed_destructor_retains_runtime_code(self, kernel_symbol_runtime, tmp_path):
        lifecycle_log = tmp_path / "retained-lifecycle.log"
        runtime = kernel_symbol_runtime(lifecycle_log=lifecycle_log, finalize_failures=3)
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                textwrap.dedent("""\
                    import gc
                    import os
                    import sys
                    from pathlib import Path
                    from _task_interface import _ChipWorker

                    worker = _ChipWorker()
                    worker.init(sys.argv[1], os.devnull, os.devnull, "", device_id=0)
                    try:
                        worker.finalize()
                    except RuntimeError as error:
                        assert "device teardown failed (-77)" in str(error)
                    else:
                        raise AssertionError("teardown unexpectedly succeeded")
                    del worker
                    gc.collect()
                    assert Path(sys.argv[2]).read_text().splitlines() == ["scratch-created"]
                    successor = _ChipWorker()
                    try:
                        successor.init(sys.argv[1], os.devnull, os.devnull, "", device_id=0)
                    except RuntimeError as error:
                        assert "device 0 already has an execution Worker" in str(error)
                    else:
                        raise AssertionError("failed destructor released the device reservation")
                    os._exit(0)
                    """),
                str(runtime),
                str(lifecycle_log),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "ChipWorker::~ChipWorker: teardown failed" in result.stderr
        assert lifecycle_log.read_text().splitlines() == ["scratch-created"]

    @pytest.mark.parametrize("exit_path", ["finalize", "init_failure", "finalize_retry"])
    def test_retained_scratch_is_destroyed_before_runtime_unload(self, kernel_symbol_runtime, tmp_path, exit_path):
        lifecycle_log = tmp_path / "lifecycle.log"
        runtime = kernel_symbol_runtime(
            lifecycle_log=lifecycle_log,
            init_result=-1000 if exit_path == "init_failure" else 0,
            finalize_failures=1 if exit_path == "finalize_retry" else 0,
        )
        worker = _ChipWorker()
        try:
            if exit_path == "init_failure":
                with pytest.raises(RuntimeError, match="simpler_init failed with code -1000"):
                    worker.init(str(runtime), os.devnull, os.devnull, "", device_id=0)
            else:
                worker.init(str(runtime), os.devnull, os.devnull, "", device_id=0)
                if exit_path == "finalize_retry":
                    with pytest.raises(RuntimeError, match=r"device teardown failed \(-77\)"):
                        worker.finalize()
                    assert lifecycle_log.read_text().splitlines() == ["scratch-created"]
                worker.finalize()
        finally:
            worker.finalize()
        assert lifecycle_log.read_text().splitlines() == [
            "scratch-created",
            "scratch-destroyed",
            "context-destroyed",
            "runtime-unloaded",
        ]

    def test_default_runtime_rejects_wse_signature_before_registration(self, kernel_symbol_runtime):
        runtime = kernel_symbol_runtime(borrowed=True, memory=True)
        observer = ctypes.CDLL(str(runtime))
        worker = _ChipWorker()
        worker.init(str(runtime), os.devnull, os.devnull, "", device_id=0)
        try:
            before = observer.test_registrations()
            image = ChipCallable.build(
                signature=[ArgDirection.IN] * 1024, func_name="entry", binary=b"orch", children=[], platform="wsesim"
            )
            with pytest.raises(ValueError, match="signature capacity"):
                worker.register_callable(0, image)
            assert observer.test_registrations() == before
        finally:
            worker.finalize()

    def test_complete_runtime_lifecycle_symbols(self, kernel_symbol_runtime):
        runtime = kernel_symbol_runtime()
        worker = _ChipWorker()
        try:
            worker.init(str(runtime), os.devnull, os.devnull, "", device_id=0)
            assert worker.initialized
            assert worker.device_id == 0
        finally:
            worker.finalize()
        assert not worker.initialized
        assert worker._run_slot_grant == 0

    @pytest.mark.parametrize(
        "missing",
        (
            *_KERNEL_LIFECYCLE_SYMBOLS,
            "simpler_execution_environment_releasable_ctx",
            "simpler_get_init_error_ctx",
            "simpler_finalize_run_with_detail",
        ),
    )
    def test_missing_required_runtime_symbol_allows_retry(self, kernel_symbol_runtime, missing):
        # Resolve the complete module contract before creating a context or
        # invoking either initialization path.
        incomplete = kernel_symbol_runtime(missing=(missing,))
        complete = kernel_symbol_runtime()
        observer = ctypes.CDLL(str(incomplete))
        before = observer.test_creates(), observer.test_program_inits(), observer.test_borrowed_inits()
        assert before == (0, 0, 0)
        worker = _ChipWorker()
        try:
            with pytest.raises(RuntimeError, match=f"dlsym failed for '{missing}'"):
                worker.init(str(incomplete), os.devnull, os.devnull, "", device_id=0)
            assert not worker.initialized
            assert worker.device_id == -1
            assert worker._run_slot_grant == 0
            assert (observer.test_creates(), observer.test_program_inits(), observer.test_borrowed_inits()) == before
            worker.init(str(complete), os.devnull, os.devnull, "", device_id=0)
            assert worker.initialized
        finally:
            worker.finalize()

    def test_program_init_failure_after_kernel_symbol_resolution_allows_retry(self, kernel_symbol_runtime):
        failing = kernel_symbol_runtime(init_result=-1000)
        complete = kernel_symbol_runtime()
        worker = _ChipWorker()
        try:
            with pytest.raises(RuntimeError, match="simpler_init failed with code -1000"):
                worker.init(str(failing), os.devnull, os.devnull, "", device_id=0)
            assert not worker.initialized
            assert worker._run_slot_grant == 0
            worker.init(str(complete), os.devnull, os.devnull, "", device_id=0)
            assert worker.initialized
        finally:
            worker.finalize()

    def test_native_finalize_failure_is_reported_and_retriable(self, kernel_symbol_runtime):
        runtime = kernel_symbol_runtime(finalize_failures=1)
        worker = _ChipWorker()
        worker.init(str(runtime), os.devnull, os.devnull, "", device_id=0)
        with pytest.raises(RuntimeError, match=r"device teardown failed \(-77\)"):
            worker.finalize()
        assert worker.initialized
        assert worker.device_id == 0
        worker.finalize()
        assert not worker.initialized


class TestWorkerNativeChip:
    @pytest.mark.parametrize(
        "live, pending, generations, deliver, reads",
        [
            pytest.param(False, False, (1, 2, 3), True, [], id="idle"),
            pytest.param(False, True, (1, 3, 5), False, [], id="awaiting-activation"),
            pytest.param(True, True, (1, 3, 5), False, [], id="live-awaiting-activation"),
            pytest.param(True, False, (1, 2, 3), False, [0, 1], id="first-free-entry"),
            pytest.param(True, False, (1, 3, 5), True, [0, 1, 2], id="full-mailbox"),
        ],
    )
    def test_result_delivery_reads_only_needed_generations(
        self, monkeypatch, live, pending, generations, deliver, reads
    ):
        from simpler import worker as worker_module  # noqa: PLC0415

        words = (ctypes.c_uint64 * len(generations))(*generations)
        addresses = [ctypes.addressof(words) + i * ctypes.sizeof(ctypes.c_uint64) for i in range(len(words))]
        entry_addrs = [address - worker_module._OFF_ENTRY_GENERATION for address in addresses]
        load = worker_module._mailbox_load_u64
        observed = []

        def read_generation(address):
            observed.append(addresses.index(address))
            return load(address)

        monkeypatch.setattr(worker_module, "_mailbox_load_u64", read_generation)
        assert worker_module._can_deliver_unrequested(live, pending, entry_addrs) is deliver
        assert observed == reads

    def test_ready_frame_is_consumed_before_blocking_observation(self, l3_progress_owner):
        import simpler.worker as worker_module  # noqa: PLC0415
        from simpler.task_interface import (  # noqa: PLC0415
            MAILBOX_RUN_ENTRY_STRIDE,
            MAILBOX_RUN_ENTRY_TABLE_OFFSET,
            mailbox_run_entry_count,
        )

        worker, control, handle = l3_progress_owner
        shared = worker._chip_shms[0].buf
        assert shared is not None
        base = ctypes.addressof(ctypes.c_char.from_buffer(shared))
        request_words = [
            base
            + MAILBOX_RUN_ENTRY_TABLE_OFFSET
            + index * MAILBOX_RUN_ENTRY_STRIDE
            + worker_module._OFF_ENTRY_OBSERVATION_REQUESTED
            for index in range(mailbox_run_entry_count(2))
        ]
        frame_states = [
            base + (index + 1) * worker_module.MAILBOX_FRAME_SIZE + worker_module._OFF_STATE
            for index in range(worker_module.MAILBOX_REQUEST_FRAMES)
        ]

        def wait_for_word(addresses, expected):
            deadline = time.monotonic() + 3
            while not any(worker_module._mailbox_load_i32(word) == expected for word in addresses):
                assert time.monotonic() < deadline, "parent did not publish the expected mailbox state"
                time.sleep(0.001)

        # Hold the child's execution poll after the frame scan and before result observation.
        control.test_progress_set(29, 1)
        control.test_progress_set(9, 1)
        first = worker.submit(handle)
        second = None
        observer = threading.Thread(target=first.wait, kwargs={"timeout": 10})
        try:
            assert control.test_progress_wait(30, 1, 3000)
            control.test_progress_set(9, 0)
            # B needs A's acceptance to receive permission on its first frame.
            deadline = time.monotonic() + 3
            while not worker._orch._run_accepted(first._run_id):  # noqa: SLF001
                assert time.monotonic() < deadline, "A never reached native acceptance"
                time.sleep(0.001)
            observer.start()
            wait_for_word(request_words, 1)
            second = worker.submit(handle)
            wait_for_word(frame_states, worker_module._TASK_READY)
            control.test_progress_set(31, 1)

            assert control.test_progress_wait(0, 2, 2000), "B must prepare while A's result is still pending"
            assert control.test_progress_wait(1, 2, 2000), "B must launch before A's observer returns"
            assert control.test_progress_get(40) == 1, "B must join A's FIFO"
            assert observer.is_alive()
        finally:
            for release in (31, 28, 16, 3):
                control.test_progress_set(release, 1)
            if observer.ident is not None:
                observer.join(10)
                assert not observer.is_alive()
            first.wait(timeout=10)
            if second is not None:
                second.wait(timeout=10)

    def test_l3_late_successor_stages_while_predecessor_observation_is_pending(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        first = worker.submit(handle)
        assert control.test_progress_wait(1, 1, 5000)
        results = []

        def wait_first():
            try:
                first.wait(timeout=10)
                results.append("delivered")
            except BaseException as error:
                results.append(error)

        waiter = threading.Thread(target=wait_first)
        waiter.start()
        second = None
        try:
            deadline = time.monotonic() + 3.0
            while not (control.test_progress_get(38) or control.test_progress_get(6)):
                assert time.monotonic() < deadline, "A never entered native observation"
                threading.Event().wait(0.001)
            # This frame does not exist until AFTER the request has entered
            # native observation. The old pre-wait mailbox rescan cannot see it.
            second = worker.submit(handle)
            assert control.test_progress_wait(0, 2, 1000), "B's late frame was not prepared while A ran"
            assert control.test_progress_get(6) == 0, "A entered a blocking physical wait"
            assert control.test_progress_get(2) == control.test_progress_get(37) == 0
            assert control.test_progress_get(38) == 1, "A entered its native observation more than once"
            assert not first.done and not results
        finally:
            control.test_progress_set(3, 1)
            waiter.join(10)
            assert not waiter.is_alive()
            if second is not None:
                second.wait(timeout=10)
        assert results == ["delivered"]
        assert control.test_progress_get(6) == 0

    def test_l3_newly_staged_successor_activates_before_requested_predecessor_observation(self, l3_progress_owner):
        from simpler import worker as worker_module  # noqa: PLC0415
        from simpler.task_interface import (  # noqa: PLC0415
            MAILBOX_RUN_ENTRY_STRIDE,
            MAILBOX_RUN_ENTRY_TABLE_OFFSET,
            mailbox_run_entry_count,
        )

        worker, control, handle = l3_progress_owner
        control.test_progress_set(26, 1)
        control.test_progress_set(29, 1)
        # Hold A's native acceptance until the parent has sent B without
        # permission. This exercises a real delayed ACTIVATE.
        control.test_progress_set(46, 1)
        first = worker.submit(handle)
        second = worker.submit(handle)
        result = []
        waiter = None
        wait_called = threading.Event()

        def entry_snapshot(dispatch_id):
            shared = worker._chip_shms[0].buf  # noqa: SLF001 -- identity-checked observation of actual parent publication
            assert shared is not None
            count = mailbox_run_entry_count(2)
            base = ctypes.addressof(ctypes.c_char.from_buffer(shared))
            for index in range(count):
                offset = MAILBOX_RUN_ENTRY_TABLE_OFFSET + index * MAILBOX_RUN_ENTRY_STRIDE
                address = base + offset
                generation = worker_module._mailbox_load_u64(address + worker_module._OFF_ENTRY_GENERATION)
                if generation % 2 == 0:
                    continue
                view = shared[offset : offset + MAILBOX_RUN_ENTRY_STRIDE]
                try:
                    identity = worker_module._read_run_entry_identity(view)
                finally:
                    view.release()
                state = worker_module._mailbox_load_i32(address + worker_module._OFF_ENTRY_STATE)
                requested = worker_module._mailbox_load_i32(address + worker_module._OFF_ENTRY_OBSERVATION_REQUESTED)
                if worker_module._mailbox_load_u64(address + worker_module._OFF_ENTRY_GENERATION) != generation:
                    continue
                if identity.dispatch_id == dispatch_id:
                    return {
                        "identity": identity,
                        "entry_generation": generation,
                        "state": state,
                        "requested": requested,
                    }
            return None

        def wait_entry(dispatch_id, condition):
            deadline = time.monotonic() + 5.0
            while True:
                row = entry_snapshot(dispatch_id)
                if row is not None and condition(row):
                    return row
                assert time.monotonic() < deadline, f"entry {dispatch_id} did not reach its actual parent state: {row}"
                threading.Event().wait(0.001)

        def wait_first():
            wait_called.set()
            try:
                first.wait(timeout=10)
                result.append("delivered")
            except BaseException as error:
                result.append(error)

        try:
            wait_entry(2, lambda row: row["state"] == worker_module._IDLE)
            assert control.test_progress_get(1) == 0
            control.test_progress_set(47, 1)
            assert control.test_progress_wait(27, 1, 5000), "B must be inside the existing native prepare leaf"
            waiter = threading.Thread(target=wait_first)
            waiter.start()
            assert wait_called.wait(5)
            # Native producer registration is proved separately at the real
            # Orchestrator/endpoint seam; thread entry alone is not that proof.
            assert control.test_progress_get(2) == 0, "the child is still in B prepare, before A observation"
            control.test_progress_set(9, 1)
            control.test_progress_set(28, 1)
            assert control.test_progress_wait(30, 1, 5000), "A poll follows B staging, before this iteration's observer"
            # The actual parent, not the test, authorizes B while the child is
            # held after staging. A's first request must follow that publication.
            before_release = wait_entry(2, lambda row: row["state"] == worker_module._ACTIVATE)
            first_requested = wait_entry(1, lambda row: row["requested"] == 1)
            control.test_progress_set(31, 1)
            assert control.test_progress_wait(2, 1, 5000), "A strong observer must reach its controlled native leaf"
            second_activated = wait_entry(
                2,
                lambda row: row["state"]
                in (
                    worker_module._ACTIVATE,
                    worker_module._TASK_LAUNCHED,
                    worker_module._TASK_ENDED,
                ),
            )
            launched = control.test_progress_get(1)
            print(
                "STAGED_OBSERVER_ORDER "
                + json.dumps(
                    {
                        "parent_pid": os.getpid(),
                        "child_pid": control.test_progress_get(5),
                        "first_requested": first_requested,
                        "second_before_poll_release": before_release,
                        "second_activated": second_activated,
                        "native_prepares": control.test_progress_get(0),
                        "native_launches": launched,
                        "strong_observers": control.test_progress_get(2),
                        "native_finalizes": control.test_progress_get(4),
                    }
                ),
                flush=True,
            )
            assert control.test_progress_get(5) != os.getpid(), "this must exercise the real forked child"
            assert not result, "A observer must still be held by the existing transport leaf"
            assert launched == 2, "A's requested observer blocked the already parent-authorized successor B"
        finally:
            control.test_progress_set(47, 1)
            control.test_progress_set(31, 1)
            control.test_progress_set(28, 1)
            control.test_progress_set(3, 1)
            if waiter is not None:
                waiter.join(10)
                assert not waiter.is_alive(), "A waiter must unwind after the controlled release"
            first.wait(timeout=10)
            second.wait(timeout=10)

    @pytest.mark.parametrize("mapped", [False, True])
    @pytest.mark.parametrize("recovery_required", [False, True], ids=["safe-terminal", "unproven-terminal"])
    def test_staged_observation_snapshot_never_reads_a_terminal_published_entry(
        self, monkeypatch, mapped, recovery_required
    ):
        import ast  # noqa: PLC0415
        import inspect  # noqa: PLC0415

        from simpler import worker as worker_module  # noqa: PLC0415

        # Execute the actual helper and observer loop, without native/runtime
        # setup. The leaf makes every access after B's final publication fail.
        tree = ast.parse(inspect.getsource(worker_module._run_chip_main_loop))
        frame_loop = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "run_staged_frame_loop"
        )
        activation = next(
            node
            for node in frame_loop.body
            if isinstance(node, ast.FunctionDef) and node.name == "activate_pending_runs"
        )
        held_enqueue = next(
            node
            for node in frame_loop.body
            if isinstance(node, ast.FunctionDef) and node.name == "enqueue_held_if_authorized"
        )
        cleanup = [
            node
            for node in frame_loop.body
            if isinstance(node, ast.FunctionDef)
            and node.name in {"abandon_before_launch", "discard_unlaunched_ccu", "settle_before_launch"}
        ]
        observation = next(
            node
            for node in ast.walk(frame_loop)
            if isinstance(node, ast.For)
            and any(isinstance(child, ast.Name) and child.id == "requested" for child in ast.walk(node))
        )
        events = []
        terminal_b = False
        a_run = SimpleNamespace(launched=True, lane_poisoned=False)
        # A terminal native run returns from abandon without changing its cleanup proof.
        b_run = SimpleNamespace(abandon=lambda: events.append("abandon-b"), _owner_recovery_required=recovery_required)
        a = SimpleNamespace(
            index=0,
            identity=worker_module._RunEntryIdentity(1, 0, 1, 1, 0, 0, 1),
            entry_addr=100,
            activated=True,
            native_activated=True,
            prepare_ordered=False,
            chip_run=a_run,
            ended_published=True,
            observation_requested=False,
        )
        b = SimpleNamespace(
            index=1,
            identity=worker_module._RunEntryIdentity(2, 1, 1, 2, 1, 0, 1),
            entry_addr=200,
            activated=False,
            native_activated=False,
            enqueued_held=False,
            prepare_ordered=False,
            ccu_binding=None,
            cancelled_before_launch=False,
            chip_run=b_run,
            ended_published=False,
            observation_requested=False,
        )
        # A still owns its entry. B's published dispatch no longer matches.
        a.entry_buf = bytes(worker_module._OFF_ENTRY_RUN_ID) + struct.pack("=7Q", *a.identity)
        b.entry_buf = bytes(worker_module._OFF_ENTRY_RUN_ID) + struct.pack("=7Q", *b.identity._replace(dispatch_id=3))
        staged_runs = {0: a, 1: b}
        host_uses = {b.identity} if mapped else set()

        def load(address):
            if terminal_b and address >= b.entry_addr:
                raise AssertionError("read B after its final terminal publication")
            if address in (
                a.entry_addr + worker_module._OFF_ENTRY_PREPARE_ORDERED,
                b.entry_addr + worker_module._OFF_ENTRY_PREPARE_ORDERED,
            ):
                return 0
            return worker_module._ACTIVATE if address == b.entry_addr + worker_module._OFF_ENTRY_STATE else 1

        def fail(staged, message):
            nonlocal terminal_b
            assert staged is b and "stale activation" in message
            events.append("terminal-b")
            terminal_b = True

        def publish(staged):
            assert staged is a
            events.append("observe-a")
            staged_runs.pop(staged.index)
            return 0, ""

        wrapper = ast.FunctionDef(
            name="exercise",
            args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=[ast.parse('shutdown_message = ""').body[0], *cleanup, held_enqueue, activation, observation],
            decorator_list=[],
        )

        def release_host_use(identity):
            assert identity == b.identity
            host_uses.remove(identity)
            events.append("release-host-b")

        def reject_generation_read(address):
            pytest.fail(f"requested result must not scan mailbox generations at {address}")

        monkeypatch.setattr(worker_module, "_mailbox_load_u64", reject_generation_read)
        context = {
            "_StagedRun": SimpleNamespace,
            "import_registry": SimpleNamespace(
                host_mappings=SimpleNamespace(release=release_host_use) if mapped else None
            ),
            "_format_exc": worker_module._format_exc,
            "staged_runs": staged_runs,
            "ordered": [a, b],
            "device_id": 0,
            "live_execution": False,
            "pending_activation": True,
            "entry_addrs": [a.entry_addr, b.entry_addr],
            "_can_deliver_unrequested": worker_module._can_deliver_unrequested,
            "state_addr0": 0,
            "state_addr1": 4,
            "ready_states": set(),
            "_mailbox_load_i32": load,
            "fail_run": fail,
            "publish_completed_run": publish,
            **{
                name: getattr(worker_module, name)
                for name in (
                    "_ACTIVATE",
                    "_CANCEL_STAGED",
                    "_FRAME_STAGED",
                    "_OFF_ENTRY_STATE",
                    "_OFF_ENTRY_PREPARE_ORDERED",
                    "_OFF_ENTRY_OBSERVATION_REQUESTED",
                )
            },
        }
        code = compile(
            ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])),
            str(Path(worker_module.__file__)),
            "exec",
        )
        exec(code, context)  # noqa: S102 -- source-connected host-only loop control, no SDK or replacement executor
        context["exercise"]()
        expected = ["abandon-b"]
        if mapped and not recovery_required:
            expected.append("release-host-b")
        assert events == [*expected, "terminal-b", "observe-a"]
        assert host_uses == ({b.identity} if mapped and recovery_required else set())
        assert not staged_runs

    def test_l3_failed_child_does_not_freshly_publish_unobserved_successor_success(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        control.test_progress_set(12, 1)  # One native observer reports an error; the later observer returns zero.
        control.test_progress_set(18, 507018)
        first = worker.submit(handle)
        second = worker.submit(handle)
        assert control.test_progress_wait(1, 2, 5000)
        assert control.test_progress_get(5) != os.getpid(), "the native leaves must execute in the forked child"
        outcomes = {}
        try:
            control.test_progress_set(9, 1)
            control.test_progress_set(10, 1)
            assert control.test_progress_wait(2, 1, 5000), "A's real native observer must reach its release barrier"
            assert control.test_progress_get(37) >= 2, "both calls must have actual physical COMPLETE receipts"
            assert not first.done and not second.done, "neither call has a semantic result before observation"
            assert control.test_progress_get(4) == 0, "neither call has delivered a semantic result"
            control.test_progress_set(16, 1)
            for name, run in (("first", first), ("second", second)):
                try:
                    run.wait(timeout=5)
                except RuntimeError as error:
                    outcomes[name] = str(error)
                else:
                    outcomes[name] = None
            facts = {
                "child_pid": control.test_progress_get(5),
                "launches": control.test_progress_get(1),
                "native_observers": control.test_progress_get(2),
                "observer_order": [control.test_progress_get(13), control.test_progress_get(14)],
                "native_results": [control.test_progress_get(17), control.test_progress_get(19)],
                "finalizes": control.test_progress_get(4),
                "public_outcomes": outcomes,
            }
            print(f"OBSERVATION_RACE_FACTS {facts}", flush=True)
            assert outcomes["first"] is not None and "507018" in outcomes["first"]
            assert facts["observer_order"] == [1, 2]
            assert facts["native_results"] == [507018, 0]
            assert facts["finalizes"] == 2
            assert outcomes["second"] is not None, (
                "the failed child freshly published success for its still-unobserved successor during teardown; "
                f"facts={facts}"
            )
            assert "507018" in outcomes["second"]
            original_identity = re.search(r"\(run_id=1 slot=0 generation=1 dispatch_id=1\)", outcomes["first"])
            assert original_identity is not None
            assert original_identity.group() in outcomes["second"]
        finally:
            control.test_progress_set(3, 1)

    @pytest.mark.parametrize("l3_progress_owner", [1, 2], indirect=True)
    def test_l3_explicit_wait_polls_a_launched_call_before_physical_end(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        run = worker.submit(handle)
        assert control.test_progress_wait(1, 1, 5000)
        result = []

        def wait():
            try:
                run.wait(timeout=10)
                result.append("delivered")
            except BaseException as error:
                result.append(error)

        waiter = threading.Thread(target=wait)
        waiter.start()
        try:
            assert control.test_progress_wait(38, 1, 5000), "explicit wait never armed the native completion budget"
            assert control.test_progress_get(6) == 0
            assert not result
            assert control.test_progress_get(9) == 0, "the physical poll must remain not-ready"
        finally:
            control.test_progress_set(3, 1)
            waiter.join(10)
        assert not waiter.is_alive()
        assert result == ["delivered"]
        assert control.test_progress_get(2) == 1
        assert control.test_progress_get(4) == 1

    def test_l3_requested_observation_times_out_without_false_end(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        run = worker.submit(handle)
        assert control.test_progress_wait(1, 1, 5000)
        result = []

        def wait():
            try:
                run.wait(timeout=10)
                result.append("delivered")
            except BaseException as error:
                result.append(error)

        waiter = threading.Thread(target=wait)
        waiter.start()
        try:
            assert control.test_progress_wait(38, 1, 5000)
            control.test_progress_set(39, 507047)
            # Expiry must still reach native cleanup without a physical completion receipt.
            assert control.test_progress_wait(2, 1, 5000)
            assert control.test_progress_get(37) == control.test_progress_get(6) == 0
            assert not run.done
            assert control.test_progress_get(38) == 1
        finally:
            control.test_progress_set(3, 1)
            waiter.join(10)
        assert not waiter.is_alive()
        assert len(result) == 1 and isinstance(result[0], RuntimeError)
        assert "progress_run_observation failed with code 507047" in str(result[0])
        assert control.test_progress_get(4) == 1

    @pytest.mark.parametrize("cleanup_refusal", [False, True], ids=["wait-incomplete", "finalize-refused"])
    def test_l3_observation_failure_retains_unfinished_joined_runs_until_owner_close(
        self, l3_progress_owner, cleanup_refusal
    ):
        worker, control, handle = l3_progress_owner
        first = worker.submit(handle)
        assert control.test_progress_wait(1, 1, 5000)
        results = []

        def wait_first():
            try:
                first.wait(timeout=10)
                results.append("delivered")
            except BaseException as error:
                results.append(error)

        waiter = threading.Thread(target=wait_first)
        waiter.start()
        second = None
        try:
            assert control.test_progress_wait(38, 1, 5000)
            second = worker.submit(handle)
            assert control.test_progress_wait(1, 2, 5000)
            assert control.test_progress_get(40) == 1, "B must actually be joined behind A"
            assert control.test_progress_get(37) == 0, "neither run has a physical completion receipt"

            # Adapter reports an SDK timeout for A. Both runs remain physically
            # pending: either strong wait is incomplete, or the checked native
            # finalizer refuses reclamation. Only the owner can recover.
            control.test_progress_set(32, 507047)
            control.test_progress_set(41, int(not cleanup_refusal))
            if cleanup_refusal:
                control.test_progress_set(18, 507047)
                control.test_progress_set(33, -1000)
            control.test_progress_set(16, 1)
            control.test_progress_set(39, 507047)
            waiter.join(10)
            assert not waiter.is_alive()
            assert len(results) == 1 and isinstance(results[0], RuntimeError)
            assert "507047" in str(results[0])
            with pytest.raises(RuntimeError, match="507047"):
                first.wait(timeout=5)
            with pytest.raises(RuntimeError, match="507047") as second_failure:
                second.wait(timeout=5)
            with pytest.raises(RuntimeError, match="507047") as second_retry:
                second.wait(timeout=5)
            assert str(second_retry.value) == str(second_failure.value)
            # The parent can report both errors before the child finishes draining the joined run.
            assert control.test_progress_wait(43, 2, 5000), "unproved native borrows must be retained"
            if cleanup_refusal:
                assert control.test_progress_get(4) >= 2
                assert control.test_progress_get(42) == 0
            else:
                assert control.test_progress_get(42) >= 2
                assert control.test_progress_get(4) == 0
            assert control.test_progress_get(37) == 0
            # Once A fails, the existing owner teardown may attempt B's bounded
            # physical wait. It still cannot prove completion in this scenario.
            assert control.test_progress_get(6) == 1
            assert control.test_progress_get(45) == 0, "unproved carriers must not be destroyed"
            worker.close()
            assert control.test_progress_get(44) == 1, "only the owner close discharges unresolved debt"
            assert control.test_progress_get(37) == control.test_progress_get(45) == 0
        finally:
            control.test_progress_set(3, 1)
            waiter.join(10)
            assert not waiter.is_alive()

    @pytest.mark.parametrize("semantic_terminal_owner", [2], indirect=True, ids=["staged-grant2"])
    def test_refill_launches_before_a_predecessor_strong_observer(self, semantic_terminal_owner):
        worker, control, handle, _entry_state = semantic_terminal_owner

        def submit():
            return worker.submit(handle)

        first = submit()
        second = submit()
        assert control.test_progress_wait(1, 2, 5000), "A and B were not both actually launched"
        assert control.test_progress_get(5) == worker._chip_pids[0] != os.getpid()
        assert control.test_progress_get(9) == control.test_progress_get(10) == 0
        third, errors = [], []
        submit_finished = threading.Event()

        def submit_third():
            try:
                third.append(submit())
            except BaseException as error:  # noqa: BLE001 -- relayed after the owned submitter joins
                errors.append(error)
            finally:
                submit_finished.set()

        submitter = threading.Thread(target=submit_third)
        submitter.start()
        try:
            assert worker._orch is not None
            deadline = time.monotonic() + 5
            while worker._orch._o._begin_run_waiter_count_for_test() == 0:
                assert not submit_finished.is_set(), "C was not parked behind the two accepted runs"
                assert time.monotonic() < deadline, "C never reached actual parent admission waiting"
                submit_finished.wait(0.001)
            # Only A's physical boundary is released. B and the strong observer stay held.
            control.test_progress_set(9, 1)
            assert control.test_progress_wait(37, 1, 5000), "A's real CAPI never returned physical COMPLETE"
            launched = bool(control.test_progress_wait(1, 3, 5000))
            facts = {
                "A_done": first.done,
                "B_done": second.done,
                "B_physical_word": control.test_progress_get(10),
                "launches": control.test_progress_get(1),
                "physical_returns": control.test_progress_get(37),
                "strong_observers": control.test_progress_get(2),
                "observer_release_word": control.test_progress_get(16),
                "finalizes": control.test_progress_get(4),
                "C_admission_waiters": worker._orch._o._begin_run_waiter_count_for_test(),
                "errors": [str(error) for error in errors],
            }
            print("SEMANTIC_REFILL_CONTROL " + json.dumps(facts, sort_keys=True), flush=True)
            assert not errors
            assert control.test_progress_get(10) == control.test_progress_get(16) == 0
            assert launched, "C did not launch while only A's physical boundary had completed"
            assert control.test_progress_get(2) == 0, "A's strong observer ran before C could refill behind B"
        finally:
            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)
            submitter.join(10)
        assert not submitter.is_alive() and not errors
        for run in [first, second, *third]:
            run.wait(timeout=5)

    @pytest.mark.parametrize("observed_rc", [0, -735], ids=["success", "observed-error"])
    def test_chip_child_waits_for_observation_before_terminal(self, semantic_terminal_owner, observed_rc):
        import simpler.worker as worker_module  # noqa: PLC0415

        worker, control, handle, entry_state = semantic_terminal_owner
        control.test_progress_set(18, observed_rc)
        control.test_progress_set(9, 1)
        run = worker.submit(handle)
        assert control.test_progress_wait(1, 1, 5000), "the real child did not launch"
        assert control.test_progress_get(5) == worker._chip_pids[0] != os.getpid()
        control.test_progress_set(9, 1)
        try:
            assert control.test_progress_wait(2, 1, 5000), "physical completion never reached strong observation"
            assert control.test_progress_get(37) >= 1, "the actual physical-completion CAPI never returned complete"
            state_before = entry_state(run._run_id)
            assert state_before not in (worker_module._TASK_DONE, worker_module._TASK_FAILED)
            assert not run.done, "physical completion alone published a semantic terminal result"
            assert control.test_progress_get(4) == 0, "finalization escaped the blocked observer"
        finally:
            control.test_progress_set(16, 1)
        if observed_rc:
            with pytest.raises(RuntimeError, match=str(observed_rc)):
                run.wait(timeout=5)
            with pytest.raises(RuntimeError, match=str(observed_rc)):
                run.wait(timeout=5)
        else:
            run.wait(timeout=5)
            run.wait(timeout=5)
        assert run.done
        assert control.test_progress_get(2) == control.test_progress_get(4) == 1
        if not observed_rc:
            assert control.test_progress_get(21) == 1001
        worker.close()
        assert worker._lifecycle is _Lifecycle.CLOSED
        print(
            "SEMANTIC_TERMINAL_BRIDGE "
            + json.dumps(
                {
                    "grant": worker._chip_run_resource_set_counts[0],
                    "observed_rc": observed_rc,
                    "physical_returns": control.test_progress_get(37),
                    "entry_before_observer_return": state_before,
                    "observations": control.test_progress_get(2),
                    "finalizes": control.test_progress_get(4),
                },
                sort_keys=True,
            ),
            flush=True,
        )

    def test_chip_child_close_waits_for_observation(self, semantic_terminal_owner):
        worker, control, handle, _entry_state = semantic_terminal_owner
        control.test_progress_set(9, 1)
        run = worker.submit(handle)
        assert control.test_progress_wait(1, 1, 5000)
        assert control.test_progress_wait(2, 1, 5000)
        assert control.test_progress_get(37) >= 1
        assert not run.done
        close_wait_entered = threading.Event()
        errors = []

        def boundary(phase):
            if phase == "after_election":
                close_wait_entered.set()

        def release_observer():
            try:
                assert close_wait_entered.wait(5), "owner close did not drain its unwaited handle"
                assert worker._close_completion is not None and not worker._close_completion.done
                assert control.test_progress_get(4) == 0
            except BaseException as error:  # noqa: BLE001 -- relayed after the owned helper joins
                errors.append(error)
            finally:
                control.test_progress_set(16, 1)

        # Native tree teardown stays on its real init-owner thread. The existing
        # wait hook only observes close's parent-side waiter election.
        run._wait_boundary_hook = boundary
        releaser = threading.Thread(target=release_observer)
        releaser.start()
        try:
            worker.close()
        finally:
            control.test_progress_set(16, 1)
            releaser.join(10)
        assert not releaser.is_alive()
        assert close_wait_entered.is_set() and not errors
        assert worker._lifecycle is _Lifecycle.CLOSED
        assert control.test_progress_get(2) == control.test_progress_get(4) == 1
        assert control.test_progress_get(21) == 1001
        assert run.done and not worker._accepted_run_handles
        run.wait(timeout=5)

    @pytest.mark.parametrize("carrier_destroyed", [False, True], ids=["retained-carrier", "destroyed-carrier"])
    @pytest.mark.parametrize("owner_refusal", [False, True], ids=["confirmed-close", "refused-close-retry"])
    def test_l2_early_completion_error_keeps_owner_cleanup_reachable(
        self, monkeypatch, kernel_symbol_runtime, carrier_destroyed, owner_refusal
    ):
        from simpler_setup.runtime_builder import RuntimeBuilder  # noqa: PLC0415

        runtime = kernel_symbol_runtime(
            borrowed=True, memory=True, progress=True, workspace=True, finalize_failures=int(owner_refusal)
        )
        control = ctypes.CDLL(str(runtime))
        control.test_progress_set.argtypes = [ctypes.c_int, ctypes.c_int]
        control.test_progress_set.restype = None
        control.test_progress_get.argtypes = [ctypes.c_int]
        assert control.test_progress_init() == 0
        bins = SimpleNamespace(host_path=runtime, aicpu_path=os.devnull, aicore_path=os.devnull)
        monkeypatch.setattr(RuntimeBuilder, "get_binaries", lambda *_: bins)
        worker = Worker(WorkerSpec(2, device_id=0), platform="a2a3sim", runtime="tensormap_and_ringbuffer")
        target = worker.register(
            ChipCallable.build(signature=[ArgDirection.IN], func_name="early_error", binary=b"\0", children=[])
        )
        worker.init()
        impl = worker._chip_worker
        assert impl is not None
        closed_before = control.test_closes()
        backing = Buffer.wrap(address=0x9000, nbytes=64, location=worker.device_location)
        args = TaskArgs()
        args.add_tensor(Tensor(backing, shapes=(4,), dtype=DataType.FLOAT32), TensorArgType.INPUT)
        released = []
        original_release = worker._release_all_buffers

        def release_buffers():
            assert not impl.initialized, "owner Buffers must remain live until native close succeeds"
            released.append(True)
            original_release()

        monkeypatch.setattr(worker, "_release_all_buffers", release_buffers)
        run = None
        try:
            control.test_progress_set(32, 507015)
            control.test_progress_set(18, 507015)
            control.test_progress_set(16, 1)
            control.test_progress_set(33, 0 if carrier_destroyed else -1000)
            run = worker.submit(target, args)
            assert run._run_id is not None
            chip_run = worker._chip_run_for(run._run_id)
            assert chip_run is not None
            keepalive = run._keepalive
            with pytest.raises(
                RuntimeError,
                match=r"wait_native_run_completion failed with code 507015 "
                r"\(run_id=0 slot=0 generation=1 dispatch_id=0\)",
            ):
                run.wait()
            status, report = impl.workspace_report()
            assert status == "available" and report["live_blocked"] == (not carrier_destroyed)
            assert chip_run._owner_recovery_required
            facts = {
                "completion_waits": control.test_progress_get(6),
                "strong_waits": control.test_progress_get(2),
                "run_finalizes": control.test_progress_get(4),
                "owner_closes": control.test_closes() - closed_before,
                "accepted": len(worker._accepted_run_handles),
                "abandoned": len(worker._abandoned_run_handles),
                "live_workspace": report["live_blocked"],
            }
            print(f"EARLY_COMPLETION_CLEANUP_FACTS {facts}", flush=True)
            assert facts["completion_waits"] == facts["strong_waits"] == facts["run_finalizes"] == 1
            assert facts["owner_closes"] == 0
            assert run._keepalive is keepalive and run._finalization_abandoned
            assert worker._abandoned_run_handles == [run] and worker._chip_source_uses
            assert control.test_progress_get(36) == 1
            with pytest.raises(RuntimeError, match="in-flight"):
                backing.close()
            if owner_refusal:
                with pytest.raises(RuntimeError, match="device teardown failed.*-77"):
                    worker.close()
                assert impl.initialized and worker._chip_worker is impl
                assert not released and not backing.closed
                assert run._keepalive is keepalive and worker._chip_source_uses
                assert worker._abandoned_run_handles == [run]
            worker.close()
            assert control.test_closes() - closed_before == 1 + owner_refusal
            assert len(released) == 1 and not worker._abandoned_run_handles
            assert not worker._chip_source_uses and run._keepalive is None
            backing.close()
            assert backing.closed
            assert worker._chip_worker is None
            with pytest.raises(RuntimeError, match="507015"):
                run.wait()
        finally:
            # The CPU provider has no device. Let the original code release its
            # retained carrier even when the regression assertion stops close.
            control.test_progress_set(33, 0)
            control.test_progress_set(3, 1)
            if worker._chip_worker is not None:
                worker._chip_worker.finalize()
                worker._chip_worker = None
            worker.close()
            backing.close()

    @pytest.mark.parametrize(
        ("business_error", "carrier_destroyed"),
        [(0, True), (-100, True), (-100, False)],
        ids=["healthy-destroyed", "failed-destroyed", "failed-retained"],
    )
    def test_l2_returned_error_distinguishes_cleanup_from_admission_poison(
        self, monkeypatch, kernel_symbol_runtime, business_error, carrier_destroyed
    ):
        from simpler_setup.runtime_builder import RuntimeBuilder  # noqa: PLC0415

        runtime = kernel_symbol_runtime(
            borrowed=True, memory=True, progress=True, workspace=True, finalize_failures=int(not carrier_destroyed)
        )
        control = ctypes.CDLL(str(runtime))
        control.test_progress_set.argtypes = [ctypes.c_int, ctypes.c_int]
        control.test_progress_get.argtypes = [ctypes.c_int]
        assert control.test_progress_init() == 0
        bins = SimpleNamespace(host_path=runtime, aicpu_path=os.devnull, aicore_path=os.devnull)
        monkeypatch.setattr(RuntimeBuilder, "get_binaries", lambda *_: bins)
        worker = Worker(WorkerSpec(2, device_id=0), platform="a2a3sim", runtime="host_build_graph")
        target = worker.register(
            ChipCallable.build(signature=[ArgDirection.IN], func_name="returned_error", binary=b"\0", children=[])
        )
        worker.init()
        impl = worker._chip_worker
        assert impl is not None
        memory = worker.device_memory()
        backing = memory.malloc(16)
        payload = bytearray(b"0123456789abcdef")
        worker.copy_to(backing, payload)
        args = TaskArgs()
        args.add_tensor(Tensor(backing, shapes=(4,), dtype=DataType.FLOAT32), TensorArgType.INPUT)
        control.test_progress_set(18, business_error)
        control.test_progress_set(33, 0 if carrier_destroyed else -1000)
        control.test_progress_set(3, 1)
        run = None
        try:
            run = worker.submit(target, args)
            assert run._run_id is not None
            chip_run = worker._chip_run_for(run._run_id)
            assert chip_run is not None
            assert run.done, "the physical boundary precedes strong observation"
            assert control.test_progress_get(2) == control.test_progress_get(4) == 0
            if business_error:
                with pytest.raises(RuntimeError, match="finalize_native_run failed with code -100"):
                    run.wait()
            else:
                run.wait()
            status, report = impl.workspace_report()
            assert status == "available" and report["live_blocked"] == (not carrier_destroyed)
            assert chip_run._owner_recovery_required == (not carrier_destroyed)
            facts = {
                "error": business_error,
                "live_workspace": report["live_blocked"],
                "native_finalizes": control.test_progress_get(4),
                "caller_borrow_keep": control.test_progress_get(35),
                "abandoned": len(worker._abandoned_run_handles),
                "lane_poisoned": chip_run.lane_poisoned,
            }
            print(f"RETURNED_ERROR_CLEANUP_FACTS {facts}", flush=True)
            if business_error:
                prepared = control.test_progress_get(0)
                with pytest.raises(RuntimeError, match="poisoned|ordered cleanup failed"):
                    worker.submit(target, args)
                assert control.test_progress_get(0) == prepared
                with pytest.raises(RuntimeError, match="finalize_native_run failed with code -100"):
                    run.wait()
            result = bytearray(16)
            if carrier_destroyed:
                worker.copy_from(result, backing)
                assert result == payload
                assert not worker._abandoned_run_handles and worker._ordered_cleanup_error is None
                memory.free(backing)
                assert worker._child_alloc.get(backing.identity) is None
            else:
                before = control.test_memory_calls()
                with pytest.raises(RuntimeError, match="ordered cleanup failed"):
                    worker.copy_from(result, backing)
                assert control.test_memory_calls() == before and result == bytearray(16)
                assert worker._abandoned_run_handles == [run] and run._keepalive
                # The unproven run keeps its touched identity, so the L2 in-flight guard refuses first.
                with pytest.raises(RuntimeError, match="in-flight L2 run"):
                    memory.free(backing)
                assert worker._child_alloc.get(backing.identity) is not None
                with pytest.raises(RuntimeError, match="device teardown failed.*-77"):
                    worker.close()
                assert worker._chip_worker is impl and impl.initialized and not backing.closed
                assert worker._abandoned_run_handles == [run] and run._keepalive
            control.test_progress_set(33, 0)
            worker.close()
            assert worker._chip_worker is None and not worker._abandoned_run_handles
        finally:
            # The CPU transport retains no device work beyond this controlled release.
            control.test_progress_set(33, 0)
            control.test_progress_set(3, 1)
            if worker._chip_worker is not None:
                try:
                    worker.close()
                finally:
                    if worker._chip_worker is not None:
                        worker._chip_worker.finalize()
                        worker._chip_worker = None
            worker.close()

    @pytest.mark.parametrize("reject_grant", [False, True])
    def test_chip_child_owns_native_runtime_and_finalizes_once(self, monkeypatch, kernel_symbol_runtime, reject_grant):
        import simpler.worker as worker_module  # noqa: PLC0415

        runtime = kernel_symbol_runtime(borrowed=True, memory=True)
        observer = ctypes.CDLL(str(runtime))
        registered, closed = observer.test_registrations(), observer.test_closes()
        target = ChipCallable.build(signature=[], func_name="child_native", binary=b"\0", children=[])
        bins = SimpleNamespace(host_path=runtime, aicpu_path=os.devnull, aicore_path=os.devnull)
        captured = []
        flushed = []

        def refuse_wrapper():
            pytest.fail("chip child must not construct the public ChipWorker wrapper")

        def serve(native, _buf, _mailbox, _state, device_id, registry, *_args, **_kwargs):
            assert isinstance(native, _ChipWorker)
            assert native.initialized
            assert native._execution_environment is not None
            assert native._execution_environment[4] is False
            assert registry == {}
            registry[7] = target
            worker_module._ensure_prepared(native, registry, set(), 7, device_id=device_id)
            backing = native.malloc(16)
            payload = ctypes.create_string_buffer(b"0123456789abcdef")
            result = ctypes.create_string_buffer(16)
            native.copy_to(backing, ctypes.addressof(payload), 16)
            native.copy_from(ctypes.addressof(result), backing, 16)
            assert result.raw == payload.raw[:16]
            native.free(backing)
            captured.append(native)

        # `worker.py` reaches task_interface only through `from … import`, so a
        # reintroduced wrapper construction resolves against this module's globals
        # and nowhere else. The name is absent from them today, hence raising=False.
        monkeypatch.setattr(worker_module, "ChipWorker", refuse_wrapper, raising=False)
        monkeypatch.setattr(worker_module, "_run_chip_main_loop", serve)
        monkeypatch.setattr(worker_module, "_flush_host_log_or_warn", lambda context: flushed.append(context) or True)
        # A short mapping must be rejected before the child serves a request.
        extent = worker_module.mailbox_size(1) - 1 if reject_grant else worker_module.mailbox_size(2)
        mailbox = memoryview(bytearray(extent))
        worker_module._chip_process_loop(
            mailbox,
            bins,
            0,
            worker_module.mint_owner_instance_id(),
            worker_module.mint_owner_instance_id(),
            worker_module.mint_owner_instance_id(),
            platform="a2a3sim",
            runtime="tensormap_and_ringbuffer",
        )
        assert observer.test_registrations() == registered + (not reject_grant)
        assert observer.test_closes() == closed + 1
        assert len(flushed) == 1
        if reject_grant:
            assert captured == []
            assert (
                worker_module._mailbox_load_i32(worker_module._buffer_field_addr(mailbox, worker_module._OFF_STATE))
                == worker_module._INIT_FAILED
            )
        else:
            assert len(captured) == 1
            assert not captured[0].initialized
            assert captured[0]._execution_environment is None

    @pytest.mark.parametrize("runtime", ["tensormap_and_ringbuffer", "host_build_graph"])
    @pytest.mark.parametrize("platform", ["a2a3", "a5"])
    @pytest.mark.parametrize("generation", [None, 77], ids=["owned", "borrowed"])
    @pytest.mark.parametrize("grant", [1, 2])
    def test_direct_worker_uses_runtime_grant(
        self, monkeypatch, kernel_symbol_runtime, runtime, platform, generation, grant
    ):
        import simpler.worker as worker_module  # noqa: PLC0415

        from simpler_setup import runtime_builder  # noqa: PLC0415

        host = kernel_symbol_runtime(borrowed=True, memory=True, progress=grant == 2)
        bins = SimpleNamespace(host_path=host, aicpu_path=os.devnull, aicore_path=os.devnull)
        monkeypatch.setattr(runtime_builder, "RuntimeBuilder", lambda *_: SimpleNamespace(get_binaries=lambda _: bins))
        monkeypatch.setattr(worker_module, "_a5_l2_initialized", False)
        worker = Worker(WorkerSpec(2, device_id=0), platform=platform, runtime=runtime)
        try:
            worker.init(borrowed_context_generation=generation)
            native = worker._chip_worker
            assert native is not None
            assert native._run_slot_grant == grant
            assert native.supports_joined_native_launch == (grant > 1)
            assert not native.automatic_admission
            assert native._admissible_run_resource_sets == grant
        finally:
            worker.close()

    def test_direct_worker_owns_native_chip_without_public_wrapper(self, monkeypatch, kernel_symbol_runtime):
        import simpler.worker as worker_module  # noqa: PLC0415

        from simpler_setup.runtime_builder import RuntimeBuilder  # noqa: PLC0415

        runtime = kernel_symbol_runtime(borrowed=True, memory=True)
        observer = ctypes.CDLL(str(runtime))
        registered, unregistered, closed = (
            observer.test_registrations(),
            observer.test_unregistrations(),
            observer.test_closes(),
        )
        bins = SimpleNamespace(host_path=runtime, aicpu_path=os.devnull, aicore_path=os.devnull)
        monkeypatch.setattr(RuntimeBuilder, "get_binaries", lambda *_: bins)

        def refuse_wrapper():
            pytest.fail("direct L2 must not construct the public ChipWorker wrapper")

        monkeypatch.setattr(worker_module, "ChipWorker", refuse_wrapper, raising=False)
        owner = Worker(WorkerSpec(2, device_id=0), platform="a2a3sim", runtime="tensormap_and_ringbuffer")
        target = ChipCallable.build(signature=[], func_name="native_owner", binary=b"\0", children=[])
        handle = owner.register(target)
        try:
            env = RuntimeEnv(ring_task_window=64)
            owner.init(runtime_env=env)
            env.ring_task_window = 128
            assert owner._runtime_env is not None and owner._runtime_env.ring_task_window == [64] * 4
            native = owner._chip_worker
            assert native is not None
            assert isinstance(native, _ChipWorker)
            assert native._execution_environment is not None
            assert native._execution_environment[4] is False
            assert owner._resolve_handle(handle).ref_count == 1
            assert observer.test_registrations() == registered + 1
            alias = owner.register(target)
            assert observer.test_registrations() == registered + 1
            memory = owner.device_memory()
            backing = memory.malloc(16)
            data = bytearray(b"0123456789abcdef")
            owner.copy_to(backing, data)
            output = bytearray(16)
            owner.copy_from(output, backing)
            assert output == data
            memory.free(backing)
            source = Buffer.wrap(address=0x8000, nbytes=64, location=owner.device_location)
            source.close()
            owner.unregister(alias)
            assert observer.test_unregistrations() == unregistered
            owner.unregister(handle)
            assert observer.test_unregistrations() == unregistered + 1
        finally:
            owner.close()
        assert not native.initialized and native._execution_environment is None
        assert owner._chip_worker is None and observer.test_closes() == closed + 1

    @pytest.mark.parametrize("optional_paths", [False, True])
    def test_shared_initializer_maps_binary_paths_and_runtime_options(self, monkeypatch, optional_paths):
        import simpler.task_interface as task_module  # noqa: PLC0415

        from simpler_setup.runtime_builder import RuntimeBinaries  # noqa: PLC0415

        calls = []
        fake = SimpleNamespace(init=lambda *args: calls.append(args))
        log_levels = []
        monkeypatch.setattr(task_module, "_initialize_host_log", log_levels.append)
        bins = RuntimeBinaries(host_path=Path("host.so"), aicpu_path=Path("cpu.so"), aicore_path=Path("core.o"))
        if optional_paths:
            bins.dispatcher_path = Path("dispatcher.so")
            bins.sim_context_path = Path("sim.so")
            bins.sdma_warmup_path = Path("warmup.o")
        config = RuntimeEnv(ring_task_window=64)
        task_module._initialize_chip_runtime(
            fake,
            3,
            bins,
            log_level=30,
            runtime_env=config,
            collect_across_runs=True,
            workspace_budget_bytes=1234,
            manage_workspace=True,
        )
        assert log_levels == [30]
        assert calls == [
            (
                "host.so",
                "cpu.so",
                "core.o",
                "dispatcher.so" if optional_paths else "",
                3,
                config,
                "sim.so" if optional_paths else "",
                "warmup.o" if optional_paths else "",
                True,
                1234,
                True,
                0,
            )
        ]

    def test_shared_initializer_forwards_calendar_host_contract_when_present(self, monkeypatch):
        import simpler.task_interface as task_module  # noqa: PLC0415

        from simpler_setup.runtime_builder import RuntimeBinaries  # noqa: PLC0415

        calls = []
        fake = SimpleNamespace(init=lambda *args, **kwargs: calls.append((args, kwargs)))
        monkeypatch.setattr(task_module, "_initialize_host_log", lambda *_: None)

        bins_without_contract = RuntimeBinaries(
            host_path=Path("host.so"),
            aicpu_path=Path("cpu.so"),
            aicore_path=Path("core.o"),
        )
        task_module._initialize_chip_runtime(fake, 0, bins_without_contract)
        assert calls[-1][1] == {}

        bins_with_contract = RuntimeBinaries(
            host_path=Path("host.so"),
            aicpu_path=Path("cpu.so"),
            aicore_path=Path("core.o"),
            a5_calendar_host_contract_version=2,
        )
        task_module._initialize_chip_runtime(fake, 0, bins_with_contract)
        assert calls[-1][1] == {"required_a5_calendar_host_contract": 2}

    @pytest.mark.parametrize("loaded_contract", [None, 1], ids=["missing-symbol", "v1"])
    def test_in_place_calendar_upgrade_rejects_stale_loaded_host_and_succeeds_fresh_process(
        self, tmp_path, kernel_symbol_runtime, loaded_contract
    ):
        from dataclasses import replace  # noqa: PLC0415

        import simpler.task_interface as task_module  # noqa: PLC0415

        from simpler_setup.runtime_builder import (  # noqa: PLC0415
            RuntimeBinaries,
            RuntimeBuilder,
            _binary_digest,
            _write_calendar_manifest,
        )
        from simpler_setup.runtime_compiler import place_binary  # noqa: PLC0415

        mismatch_log = tmp_path / "mismatch_lifecycle.log"
        legacy_host = kernel_symbol_runtime(calendar_host_contract=loaded_contract)
        upgraded_host = kernel_symbol_runtime(calendar_host_contract=2)
        mismatched_host = kernel_symbol_runtime(calendar_host_contract=3, lifecycle_log=mismatch_log)

        lib_dir = tmp_path / "lib"
        rt_dir = lib_dir / "a5" / "sim" / "host_build_graph"
        rt_dir.mkdir(parents=True)
        sim_ctx_src = tmp_path / "sim_ctx.cpp"
        sim_ctx_src.write_text(
            "struct SimplerHostLogState;\n"
            'extern "C" int simpler_host_log_bind_state(SimplerHostLogState *) { return 0; }\n',
            encoding="utf-8",
        )
        compiler = shutil.which("c++") or shutil.which("g++")
        assert compiler is not None
        sim_ctx_so = lib_dir / "libcpu_sim_context.so"
        subprocess.run(
            [compiler, "-std=c++17", "-shared", "-fPIC", str(sim_ctx_src), "-o", str(sim_ctx_so)],
            check=True,
        )

        host_dest = rt_dir / "libhost_runtime.so"
        aicpu_dest = rt_dir / "libaicpu_kernel.so"
        aicore_dest = rt_dir / "libaicore_kernel.so"
        shutil.copy2(legacy_host, host_dest)
        aicpu_dest.write_bytes(b"aicpu-old")
        aicore_dest.write_bytes(b"aicore-old")

        legacy_bins = RuntimeBinaries(
            host_path=host_dest,
            aicpu_path=aicpu_dest,
            aicore_path=aicore_dest,
            sim_context_path=sim_ctx_so,
            a5_calendar_host_contract_version=loaded_contract,
        )
        legacy_worker = _ChipWorker()
        task_module._initialize_chip_runtime(legacy_worker, 0, legacy_bins)
        try:
            observer = ctypes.CDLL(str(host_dest))
            baseline_inits = observer.test_program_inits()

            # Upgrade the directory in place while the legacy handle stays mapped.
            place_binary(upgraded_host, host_dest)
            aicpu_dest.write_bytes(b"aicpu-v2")
            aicore_dest.write_bytes(b"aicore-v2")
            _write_calendar_manifest(
                rt_dir / "calendar.sha256",
                {
                    "host": _binary_digest(host_dest),
                    "aicpu": _binary_digest(aicpu_dest),
                    "aicore": _binary_digest(aicore_dest),
                },
            )

            builder = RuntimeBuilder("a5sim")
            builder._LIB_DIR = lib_dir
            upgraded_bins = builder.get_binaries("host_build_graph", build=False)

            stale_worker = _ChipWorker()
            with pytest.raises(RuntimeError, match=rf"A5 Calendar host contract v2 \(loaded={loaded_contract or 0}\)"):
                task_module._initialize_chip_runtime(stale_worker, 0, upgraded_bins)
            assert not stale_worker.initialized
            assert observer.test_program_inits() == baseline_inits

            mismatched_dest = tmp_path / "mismatched_host.so"
            shutil.copy2(mismatched_host, mismatched_dest)
            mismatched_worker = _ChipWorker()
            try:
                with pytest.raises(RuntimeError, match="A5 Calendar host contract"):
                    task_module._initialize_chip_runtime(
                        mismatched_worker, 0, replace(upgraded_bins, host_path=mismatched_dest)
                    )
                assert not mismatched_worker.initialized
                assert mismatch_log.read_text(encoding="utf-8").splitlines() == ["runtime-unloaded"]

                valid_dest = tmp_path / "valid_upgraded_host.so"
                shutil.copy2(upgraded_host, valid_dest)
                task_module._initialize_chip_runtime(mismatched_worker, 0, replace(upgraded_bins, host_path=valid_dest))
                assert mismatched_worker.initialized
            finally:
                if mismatched_worker.initialized:
                    mismatched_worker.finalize()
        finally:
            legacy_worker.finalize()

        # A fresh process loading the upgraded directory sees no prior mapping and succeeds.
        program = """
import sys
import simpler.task_interface as task_module
from _task_interface import _ChipWorker
from pathlib import Path
from simpler_setup.runtime_builder import RuntimeBuilder

builder = RuntimeBuilder("a5sim")
builder._LIB_DIR = Path(sys.argv[1])
bins = builder.get_binaries("host_build_graph", build=False)
assert bins.a5_calendar_host_contract_version == 2
worker = _ChipWorker()
task_module._initialize_chip_runtime(worker, 0, bins)
try:
    assert worker.initialized
finally:
    worker.finalize()
"""
        result = subprocess.run(
            [sys.executable, "-c", program, str(lib_dir)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr


class TestPublicWorkerBorrowed:
    @pytest.fixture
    def owner(self, monkeypatch, kernel_symbol_runtime, request):
        from simpler_setup import runtime_builder  # noqa: PLC0415

        options = getattr(request, "param", {})
        if isinstance(options, int):
            options = {"finalize_failures": options}
        budget = options.get("budget", 0)
        runtime = kernel_symbol_runtime(
            borrowed=True,
            finalize_failures=options.get("finalize_failures", 0),
            workspace=bool(budget),
            shared_storage=options.get("storage", False),
        )
        observer = ctypes.CDLL(str(runtime))
        bins = SimpleNamespace(
            host_path=runtime,
            aicpu_path=os.devnull,
            aicore_path=os.devnull,
            sdma_warmup_path=Path("/unread/sdma_warmup_kernel.o"),
        )
        monkeypatch.setattr(runtime_builder, "RuntimeBuilder", lambda *_: SimpleNamespace(get_binaries=lambda _: bins))
        workspace_options: dict[str, Any] = {"workspace_budget_bytes": budget} if budget else {}
        worker = Worker(
            WorkerSpec(2, device_id=0),
            platform=options.get("platform", "a2a3"),
            runtime="tensormap_and_ringbuffer",
            **workspace_options,
        )
        try:
            target = ChipCallable.build(
                signature=[ArgDirection.IN], func_name="public_borrowed", binary=b"x", children=[]
            )
            handle = worker.register(target)
            worker.init(borrowed_context_generation=77)
            yield worker, handle, observer
        finally:
            observer.test_validation(0)
            observer.test_caller_validation(0)
            worker.close()

    def test_invalid_native_storage_does_not_reserve_source(self, owner):
        worker, _, _ = owner
        with pytest.raises((TypeError, ValueError), match="capsule"):
            worker.register_device_storage(object(), address=0x8000, nbytes=64)
        Buffer.wrap(address=0x8000, nbytes=64, location=worker.device_location).close()

    @pytest.fixture
    def register_storage(self, owner):
        worker, _, observer = owner
        observer.test_storage.restype = ctypes.c_void_p
        capsule = ctypes.pythonapi["PyCapsule_New"]
        capsule.restype = ctypes.py_object
        capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

        def register(generation=77, device=0, size=64):
            token = capsule(observer.test_storage(generation, device), b"simpler.NativeStorage", None)
            return worker.register_device_storage(token, address=0x8000, nbytes=size)

        return register

    @pytest.mark.parametrize("owner", [{"storage": True, "platform": "a5"}], indirect=True)
    def test_a5_rejects_external_native_storage(self, owner, register_storage):
        _, _, observer = owner
        with pytest.raises(NotImplementedError, match="A2/A3"):
            register_storage()
        assert observer.test_references() == 0

    @pytest.mark.parametrize("owner", [{"storage": True}], indirect=True)
    def test_native_storage_interrupted_adoption(self, owner, register_storage):
        _, _, observer = owner
        observer.test_interrupt(1)
        with pytest.raises(KeyboardInterrupt):
            register_storage()
        assert observer.test_references() == 0
        register_storage().close()
        assert observer.test_references() == 0

    @pytest.mark.parametrize("owner", [{"storage": True}], indirect=True)
    @pytest.mark.parametrize("boundary", ["unlock", "return"])
    @pytest.mark.parametrize("busy", [False, True])
    def test_native_storage_interrupted_wrap_delivery(self, owner, register_storage, boundary, busy):
        worker, _, observer = owner
        source = worker.device_location._source
        wrap_code = source.wrap.__func__.__code__
        fired = False

        def interrupt(frame, event, value):
            nonlocal fired
            if fired or frame.f_code is not wrap_code or source._lock.locked():
                return
            if boundary == "unlock":
                if event != "c_return" or value != source._lock.__exit__:
                    return
            elif event != "return" or value is None:
                return
            fired = True
            if busy:
                observer.test_refuse(1)
            signal.raise_signal(signal.SIGINT)

        previous = sys.getprofile()
        handler = signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            try:
                with pytest.raises(KeyboardInterrupt) as failure:
                    sys.setprofile(interrupt)
                    register_storage()
            finally:
                sys.setprofile(previous)
                signal.signal(signal.SIGINT, handler)
                observer.test_refuse(0)
            assert fired
            assert worker._active_ops == 0 and not worker._lease_depth
            assert observer.test_references() == int(busy)
            if busy:
                assert isinstance(failure.value.__cause__, RuntimeError)
                (identity,) = source._records
                assert not source.live(identity)
            replacement = register_storage()
            assert observer.test_references() == 1
            replacement.close()
            assert observer.test_references() == 0
        finally:
            for identity in tuple(source._records):
                source.close(identity)

    @pytest.mark.parametrize("owner", [{"storage": True}], indirect=True)
    @pytest.mark.parametrize("busy", [False, True])
    def test_native_storage_interrupted_lease_exit(self, owner, register_storage, monkeypatch, busy):
        worker, _, observer = owner
        lease = worker._operation_lease

        @contextlib.contextmanager
        def interrupted(api, **kwargs):
            with lease(api, **kwargs):
                yield
            if api == "register_device_storage":
                if busy:
                    observer.test_refuse(1)
                raise KeyboardInterrupt

        with monkeypatch.context() as patch:
            patch.setattr(worker, "_operation_lease", interrupted)
            with pytest.raises(KeyboardInterrupt) as failure:
                register_storage()
        assert worker._active_ops == 0 and not worker._lease_depth
        assert observer.test_references() == int(busy)
        if busy:
            assert isinstance(failure.value.__cause__, RuntimeError)
            observer.test_refuse(0)
        replacement = register_storage()
        assert observer.test_references() == 1
        replacement.close()
        assert observer.test_references() == 0

    @pytest.mark.parametrize("owner", [{"storage": True}], indirect=True)
    def test_native_storage_interrupted_rollback_retries_on_registration(self, owner, register_storage):
        worker, _, observer = owner
        observer.test_interrupt(3)
        with pytest.raises(KeyboardInterrupt) as failure:
            register_storage()
        assert isinstance(failure.value.__cause__, RuntimeError)
        assert observer.test_references() == 1
        with pytest.raises(ValueError, match="overlap"):
            Buffer.wrap(address=0x8000, nbytes=64, location=worker.device_location)
        observer.test_refuse(0)
        replacement = register_storage()
        assert observer.test_references() == 1
        replacement.close()
        assert observer.test_references() == 0

    @pytest.mark.parametrize("owner", [{"storage": True}], indirect=True)
    def test_native_storage_unconfirmed_release_blocks_reuse(self, owner, register_storage):
        worker, _, observer = owner
        source = register_storage()
        observer.test_refuse(2)
        with pytest.raises(RuntimeError, match="failed with code"):
            source.close()
        observer.test_refuse(0)
        with pytest.raises(ValueError, match="released"):
            source.to_descriptor()
        with pytest.raises(RuntimeError, match="unconfirmed"):
            source.close()
        with pytest.raises(ValueError, match="overlap"):
            register_storage()
        assert observer.test_references() == 1
        # Simulate the runtime's final sweep of the retained owner.
        worker._chip_worker.free(0x8000)
        source.close()
        assert observer.test_references() == 0

    @pytest.mark.parametrize("owner", [{"storage": True}], indirect=True)
    def test_native_storage_interrupted_release(self, owner, register_storage):
        worker, handle, observer = owner
        source = register_storage()
        args = TaskArgs()
        args.add_tensor(Tensor(source, shapes=(4,), dtype=DataType.FLOAT32))
        observer.test_interrupt(2)
        with pytest.raises(KeyboardInterrupt):
            source.close()
        assert observer.test_references() == 0
        with pytest.raises(ValueError, match="released"):
            source.to_descriptor()
        with pytest.raises(ValueError, match="released"):
            worker.prepare_submission(handle, args, caller_stream=0x1234)
        replacement = register_storage()
        source.close()
        assert observer.test_references() == 1
        replacement.close()
        assert observer.test_references() == 0

    @pytest.mark.parametrize("owner", [{"storage": True}], indirect=True)
    def test_native_storage_lifetime(self, owner, register_storage):
        worker, _, observer = owner
        register = register_storage
        for invalid in ({"generation": 76}, {"device": 1}, {"size": 32}):
            with pytest.raises(ValueError, match="storage"):
                register(**invalid)
        observer.test_refuse(1)
        with pytest.raises(RuntimeError, match="adoption"):
            register()
        assert observer.test_references() == 0
        observer.test_refuse(0)
        source = register()
        assert observer.test_references() == 1
        observer.test_validation(-88)
        with pytest.raises(ExecutionContextRefused):
            source.close()
        observer.test_validation(0)
        assert not source.closed and observer.test_references() == 1
        with pytest.raises(ValueError, match="overlap"):
            register()
        with pytest.raises(ValueError, match="overlap"):
            Buffer.wrap(address=0x8010, nbytes=16, location=worker.device_location)
        observer.test_refuse(1)
        with pytest.raises(RuntimeError, match="in use"):
            worker.release_buffer(source)
        assert not source.closed and observer.test_references() == 1
        observer.test_refuse(0)
        worker.release_buffer(source)
        assert observer.test_references() == 0
        replacement = register()
        assert source.identity != replacement.identity
        source.close()
        assert observer.test_references() == 1
        replacement.close()
        assert observer.test_references() == 0

    def test_init_and_source_identity_use_the_borrowed_environment(self, owner):
        worker, _, observer = owner
        environment = worker._chip_worker._execution_environment
        assert environment[2:] == (77, 0, True)
        assert observer.test_borrowed_inits() >= 1
        source = Buffer.wrap(address=0x8000, nbytes=64, location=worker.device_location)
        assert source.to_descriptor().identity == source.identity
        source.close()
        native = worker._chip_worker
        worker.close()
        assert native._execution_environment is None
        assert worker._chip_worker is None

    @pytest.mark.parametrize("owner", [1], indirect=True)
    def test_failed_close_keeps_borrowed_binding_until_retry(self, owner):
        worker, _, observer = owner
        native = worker._chip_worker
        environment = native._execution_environment
        with pytest.raises(RuntimeError, match="teardown"):
            worker.close()
        assert worker._lifecycle is _Lifecycle.CLOSED
        assert native.initialized and native._execution_environment == environment
        assert observer.test_destroys() == 0
        worker.close()
        assert not native.initialized and native._execution_environment is None
        assert worker._cleanup_journal.empty
        assert observer.test_destroys() == 1

    @pytest.mark.parametrize("owner", [{"budget": 4096}], indirect=True)
    def test_workspace_budget_reaches_borrowed_native_init(self, owner):
        worker, _, _ = owner
        status, report = worker._chip_worker.workspace_report()
        assert status == "available"
        assert report["budget_enforced"] == 1 and report["limit_bytes"] == 4096

    @pytest.mark.parametrize("stream", [None, 0, -1, True, 0.5, 1 << 64])
    def test_missing_or_invalid_stream_does_not_publish_a_run(self, owner, stream):
        worker, handle, _ = owner
        source = Buffer.wrap(address=0x8000, nbytes=64, location=worker.device_location)
        args = TaskArgs()
        args.add_tensor(Tensor(source, shapes=(4,), dtype=DataType.FLOAT32))
        try:
            with pytest.raises((TypeError, ValueError)):
                worker.submit(handle, args, caller_stream=stream)
            assert worker._chip_run_seq == 0
            assert not worker._chip_run_touched_identities and not worker._chip_source_uses
            assert not worker._source_context_failed and worker._chip_import_registry is None
        finally:
            source.close()

    def test_caller_refusal_precedes_mapping_and_source_reservation(self, owner):
        worker, handle, observer = owner
        source = Buffer.wrap(address=0x8000, nbytes=64, location=worker.device_location)
        args = TaskArgs()
        args.add_tensor(Tensor(source, shapes=(4,), dtype=DataType.FLOAT32))
        try:
            observer.test_caller_validation(-1004)
            with pytest.raises(RuntimeError, match="caller-stream validation"):
                worker.submit(handle, args, caller_stream=0x1234)
            assert worker._lifecycle is _Lifecycle.READY and worker._chip_run_seq == 0
            assert not worker._chip_source_uses and not worker._source_attachments
            assert not worker._source_context_failed and worker._chip_import_registry is None
        finally:
            observer.test_caller_validation(0)
            source.close()

    def test_h2d_request_is_refused_before_import(self, owner):
        from simpler.buffer import wrap_fork_inherited  # noqa: PLC0415

        worker, handle, _ = owner
        host = wrap_fork_inherited(0x1000, 64, worker._owner_instance_id, 55)
        args = TaskArgs()
        args.add_tensor(Tensor(host, shapes=(4,), dtype=DataType.FLOAT32))
        with pytest.raises(ValueError, match="does not copy HOST"):
            worker.submit(handle, args, caller_stream=0x1234)
        assert not worker._source_context_failed and worker._chip_import_registry is None
        assert worker._chip_run_seq == 0

    @pytest.mark.parametrize("generation", [0, -1, True, 1.5, 1 << 64])
    def test_invalid_generation_is_rejected_before_startup(self, generation):
        worker = Worker(WorkerSpec(2, device_id=0), platform="a2a3")
        with pytest.raises((TypeError, ValueError)):
            worker.init(borrowed_context_generation=generation)
        assert worker._lifecycle is _Lifecycle.NEW and worker._chip_worker is None
        worker.close()

    @pytest.mark.parametrize(("spec", "platform"), [(WorkerSpec(3), "a2a3"), (WorkerSpec(2, device_id=0), "a2a3sim")])
    def test_borrowed_context_does_not_cross_a_hierarchy_or_simulator(self, spec, platform):
        worker = Worker(spec, platform=platform)
        with pytest.raises(ValueError, match="direct L2|onboard"):
            worker.init(borrowed_context_generation=77)
        assert worker._lifecycle is _Lifecycle.NEW
        worker.close()

    def test_hierarchical_submit_refuses_a_process_local_stream(self):
        worker = Worker(WorkerSpec(3))
        with pytest.raises(ValueError, match="direct L2"):
            worker.submit(worker.register(lambda *_: None, kind="orch"), caller_stream=0x1234)
        assert worker._lifecycle is _Lifecycle.NEW
        worker.close()


class TestChipWorkerDeviceOwner:
    @pytest.mark.parametrize("first_borrowed", [False, True])
    @pytest.mark.parametrize("second_borrowed", [False, True])
    @pytest.mark.parametrize("different_runtime", [False, True])
    def test_same_device_refused_before_context_creation(
        self, kernel_symbol_runtime, tmp_path, first_borrowed, second_borrowed, different_runtime
    ):
        runtime = kernel_symbol_runtime(borrowed=True)
        other_runtime = shutil.copyfile(runtime, tmp_path / "other.so") if different_runtime else runtime
        observer = ctypes.CDLL(str(other_runtime))
        first, second, other_device = _ChipWorker(), _ChipWorker(), _ChipWorker()
        first_options = {"borrowed_context_generation": 77} if first_borrowed else {}
        second_options = {"borrowed_context_generation": 88} if second_borrowed else {}
        try:
            first.init(str(runtime), os.devnull, os.devnull, "", 0, **first_options)
            environment = first._execution_environment
            before = observer.test_creates(), observer.test_program_inits(), observer.test_borrowed_inits()
            with pytest.raises(RuntimeError, match="device 0 already has an execution Worker"):
                second.init(str(other_runtime), os.devnull, os.devnull, "", 0, **second_options)
            assert before == (observer.test_creates(), observer.test_program_inits(), observer.test_borrowed_inits())
            assert first._execution_environment == environment
            assert second._execution_environment is None
            with pytest.raises(RuntimeError, match="already initialized"):
                first.init(str(runtime), os.devnull, os.devnull, "", 0, **first_options)
            other_device.init(str(other_runtime), os.devnull, os.devnull, "", 1, **second_options)
            first.finalize()
            second.init(str(other_runtime), os.devnull, os.devnull, "", 0, **second_options)
            successor_environment = second._execution_environment
            first.finalize()
            contender = _ChipWorker()
            with pytest.raises(RuntimeError, match="device 0 already has an execution Worker"):
                contender.init(str(runtime), os.devnull, os.devnull, "", 0, **first_options)
            assert second._execution_environment == successor_environment
        finally:
            first.finalize()
            second.finalize()
            other_device.finalize()

    @pytest.mark.parametrize("borrowed", [False, True])
    def test_concurrent_init_reserves_device_before_bootstrap(self, kernel_symbol_runtime, borrowed):
        runtime = kernel_symbol_runtime(borrowed=True, init_gate=True)
        observer = ctypes.CDLL(str(runtime))
        first, second = _ChipWorker(), _ChipWorker()
        options = {"borrowed_context_generation": 77} if borrowed else {}
        errors = []

        def initialize():
            try:
                first.init(str(runtime), os.devnull, os.devnull, "", 0, **options)
            except Exception as error:
                errors.append(error)

        thread = threading.Thread(target=initialize)
        thread.start()
        try:
            assert observer.test_wait_init() == 1
            before = observer.test_creates()
            with pytest.raises(RuntimeError, match="device 0 already has an execution Worker"):
                second.init(str(runtime), os.devnull, os.devnull, "", 0, **options)
            assert observer.test_creates() == before
        finally:
            observer.test_release_init()
            thread.join(10)
            assert not thread.is_alive()
            first.finalize()
            second.finalize()
        assert not errors

    @pytest.mark.parametrize("borrowed", [False, True])
    def test_failed_close_keeps_reservation_until_retry(self, kernel_symbol_runtime, borrowed):
        runtime = kernel_symbol_runtime(borrowed=True, finalize_failures=1)
        healthy = kernel_symbol_runtime(borrowed=True)
        first, successor = _ChipWorker(), _ChipWorker()
        options = {"borrowed_context_generation": 77} if borrowed else {}
        try:
            first.init(str(runtime), os.devnull, os.devnull, "", 0, **options)
            with pytest.raises(RuntimeError, match="device teardown failed"):
                first.finalize()
            with pytest.raises(RuntimeError, match="device 0 already has an execution Worker"):
                successor.init(str(healthy), os.devnull, os.devnull, "", 0, **options)
            first.finalize()
            successor.init(str(healthy), os.devnull, os.devnull, "", 0, **options)
        finally:
            first.finalize()
            successor.finalize()

    @pytest.mark.parametrize("borrowed", [False, True])
    @pytest.mark.parametrize("failed_cleanup", [False, True])
    @pytest.mark.parametrize("detail", [None, "ACL setter failed; check SIMPLER_OP_EXECUTE_TIMEOUT_US"])
    def test_init_rollback_releases_only_after_proven_cleanup(
        self, kernel_symbol_runtime, borrowed, failed_cleanup, detail
    ):
        failing = kernel_symbol_runtime(
            borrowed=True, init_result=-66, finalize_failures=int(failed_cleanup), init_error=detail
        )
        healthy = kernel_symbol_runtime(borrowed=True)
        observer = ctypes.CDLL(str(failing))
        first, successor = _ChipWorker(), _ChipWorker()
        options = {"borrowed_context_generation": 77} if borrowed else {}
        try:
            before = observer.test_closes(), observer.test_destroys()
            with pytest.raises(
                RuntimeError, match="rollback failed" if failed_cleanup else "failed with code -66"
            ) as error:
                first.init(str(failing), os.devnull, os.devnull, "", 0, **options)
            if detail is not None:
                assert detail in str(error.value)
            assert observer.test_closes() == before[0] + 1
            if failed_cleanup:
                assert observer.test_destroys() == before[1]
                assert first._execution_environment is not None
                with pytest.raises(RuntimeError, match="device 0 already has an execution Worker"):
                    successor.init(str(healthy), os.devnull, os.devnull, "", 0, **options)
                first.finalize()
            else:
                assert observer.test_destroys() == before[1] + 1
                assert first._execution_environment is None
            successor.init(str(healthy), os.devnull, os.devnull, "", 0, **options)
        finally:
            first.finalize()
            successor.finalize()

    def test_simulator_classification_keeps_virtual_device_admission(self, kernel_symbol_runtime):
        runtime = kernel_symbol_runtime()
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                textwrap.dedent("""\
                    import os
                    import sys
                    from _task_interface import _ChipWorker

                    runtime = sys.argv[1]
                    first, second = _ChipWorker(), _ChipWorker()
                    try:
                        first.init(runtime, os.devnull, os.devnull, "", 0, sim_context_path=runtime)
                        second.init(runtime, os.devnull, os.devnull, "", 0, sim_context_path=runtime)
                        assert first._execution_environment != second._execution_environment
                    finally:
                        first.finalize()
                        second.finalize()
                    """),
                str(runtime),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    @pytest.mark.parametrize("failure_stage", ["none", "native", "grant"])
    @pytest.mark.parametrize("borrowed", [False, True])
    def test_logical_terminal_close_keeps_unproven_device_reserved(
        self, kernel_symbol_runtime, failure_stage, borrowed
    ):
        runtime = kernel_symbol_runtime(
            borrowed=True,
            init_result=-66 if failure_stage == "native" else 0,
            early_failure="grant_cleanup" if failure_stage == "grant" else None,
            unproven_cleanup=True,
            init_error="init diagnostic before unproven cleanup",
        )
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                textwrap.dedent("""\
                    import os
                    import sys
                    from _task_interface import _ChipWorker

                    runtime, failure_stage, borrowed = sys.argv[1], sys.argv[2], int(sys.argv[3])
                    options = {"borrowed_context_generation": 77} if borrowed else {}
                    first, successor = _ChipWorker(), _ChipWorker()
                    if failure_stage != "none":
                        try:
                            first.init(runtime, os.devnull, os.devnull, "", 0, **options)
                        except RuntimeError as error:
                            assert "rollback" in str(error)
                            expected = "refused a grant" if failure_stage == "grant" else "failed with code -66"
                            assert expected in str(error)
                            if failure_stage == "native":
                                assert "init diagnostic before unproven cleanup" in str(error)
                            assert first._execution_environment is not None
                        else:
                            raise AssertionError("failed init unexpectedly succeeded")
                    else:
                        first.init(runtime, os.devnull, os.devnull, "", 0, **options)
                    first.finalize()
                    assert first._execution_environment is None
                    first.finalize()
                    del first
                    try:
                        successor.init(runtime, os.devnull, os.devnull, "", 0, **options)
                    except RuntimeError as error:
                        assert "device 0 already has an execution Worker" in str(error)
                    else:
                        raise AssertionError("logical terminal close released an unproven reservation")
                    successor.finalize()
                    """),
                str(runtime),
                failure_stage,
                str(int(borrowed)),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr


class TestChipWorkerExecutionEnvironment:
    @pytest.mark.parametrize("borrowed", [False, True])
    def test_environment_is_unique_and_survives_refusal(self, kernel_symbol_runtime, borrowed):
        runtime = kernel_symbol_runtime(borrowed=borrowed)
        observer = ctypes.CDLL(str(runtime))
        first, second = _ChipWorker(), _ChipWorker()
        assert first._execution_environment is None
        options = {"borrowed_context_generation": 77} if borrowed else {}
        try:
            first.init(str(runtime), os.devnull, os.devnull, "", 0, **options)
            second.init(str(runtime), os.devnull, os.devnull, "", 1, **options)
            environment = first._execution_environment
            pid, incarnation, generation, device_id, is_borrowed = environment
            assert pid == os.getpid() and incarnation > 0 and generation > 0
            assert device_id == 0 and is_borrowed is borrowed
            if borrowed:
                assert generation == 77
            assert environment != second._execution_environment
            if borrowed:
                observer.test_validation(-88)
                with pytest.raises(ExecutionContextRefused):
                    first._validate_execution_context()
                assert first._execution_environment == environment
                observer.test_validation(0)
            first.finalize()
            assert first._execution_environment is None
            assert second._execution_environment is not None
        finally:
            observer.test_validation(0)
            first.finalize()
            second.finalize()

    @pytest.mark.parametrize("borrowed", [False, True])
    @pytest.mark.parametrize(
        ("failure", "message"),
        [
            ("grant", "refused a grant .* code -89"),
            ("size", "unsupported native-run storage size/alignment"),
            ("alignment", "unsupported native-run storage size/alignment"),
        ],
    )
    def test_early_init_rollback_retires_environment_and_allows_retry(
        self, kernel_symbol_runtime, borrowed, failure, message
    ):
        failing = kernel_symbol_runtime(borrowed=borrowed, early_failure=failure)
        observer = ctypes.CDLL(str(failing))
        worker = _ChipWorker()
        options = {"borrowed_context_generation": 77} if borrowed else {}
        before = observer.test_destroys(), observer.test_closes(), observer.test_borrowed_inits()
        try:
            with pytest.raises(RuntimeError, match=message):
                worker.init(str(failing), os.devnull, os.devnull, "", 0, **options)
            assert observer.test_destroys() == before[0] + 1
            assert observer.test_closes() == before[1]
            assert observer.test_borrowed_inits() == before[2]
            assert not worker.initialized and worker._run_slot_grant == 0
            assert worker.device_id == -1
            assert worker._execution_environment is None
            healthy = kernel_symbol_runtime(borrowed=borrowed)
            successor = _ChipWorker()
            successor.init(str(healthy), os.devnull, os.devnull, "", 0, **options)
            successor.finalize()
            worker.init(str(healthy), os.devnull, os.devnull, "", 0, **options)
            assert worker.initialized and worker._run_slot_grant == 1
            environment = worker._execution_environment
            assert environment is not None and environment[0] == os.getpid()
            assert environment[2] > 0
            if borrowed:
                assert environment[2] == 77
        finally:
            worker.finalize()
        assert worker._execution_environment is None

    @pytest.mark.parametrize("borrowed", [False, True])
    def test_forked_native_owner_refuses_before_runtime_entry(self, kernel_symbol_runtime, borrowed):
        runtime = kernel_symbol_runtime(borrowed=borrowed, memory=True)
        worker = _ChipWorker()
        options = {"borrowed_context_generation": 77} if borrowed else {}
        worker.init(str(runtime), os.devnull, os.devnull, "", 0, **options)
        try:
            pid = os.fork()
            if pid == 0:
                signal.alarm(3)
                try:
                    for operation in (worker._validate_execution_context, lambda: worker.malloc(4), worker.finalize):
                        try:
                            operation()
                        except ExecutionContextRefused:
                            continue
                        os._exit(2)
                    child_owner = _ChipWorker()
                    child_owner.init(str(runtime), os.devnull, os.devnull, "", 0, **options)
                    assert child_owner._execution_environment[0] == os.getpid()
                    child_owner.finalize()
                except BaseException:
                    os._exit(3)
                os._exit(0)
            _, status = os.waitpid(pid, 0)
            assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status
            worker._validate_execution_context()
            contender = _ChipWorker()
            with pytest.raises(RuntimeError, match="device 0 already has an execution Worker"):
                contender.init(str(runtime), os.devnull, os.devnull, "", 0, **options)
        finally:
            worker.finalize()

    @pytest.mark.parametrize("borrowed", [False, True])
    def test_source_expires_after_native_finalize_while_facade_stays_ready(self, kernel_symbol_runtime, borrowed):
        runtime = kernel_symbol_runtime(borrowed=borrowed)
        native = _ChipWorker()
        options = {"borrowed_context_generation": 77} if borrowed else {}
        native.init(str(runtime), os.devnull, os.devnull, "", 0, **options)
        owner = Worker(WorkerSpec(2, device_id=0))
        owner._chip_worker = native
        owner._lifecycle = _Lifecycle.READY
        try:
            location = owner.device_location
            source = Buffer.wrap(address=0x8000, nbytes=64, location=location)
            native.finalize()
            assert owner._lifecycle is _Lifecycle.READY
            with pytest.raises(ValueError, match="live device context"):
                Buffer.wrap(address=0x9000, nbytes=64, location=location)
            with pytest.raises(ValueError, match="live device context"):
                source.to_descriptor()
            source.close()
        finally:
            native.finalize()
            owner._lifecycle = _Lifecycle.CLOSED


class TestChipWorkerBorrowedInit:
    def test_context_preflight_does_not_consume_the_binding(self, kernel_symbol_runtime):
        runtime = kernel_symbol_runtime(borrowed=True)
        observer = ctypes.CDLL(str(runtime))
        worker = _ChipWorker()
        worker.init(str(runtime), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        try:
            before = observer.test_closes(), observer.test_destroys()
            observer.test_validation(-88)
            with pytest.raises(ExecutionContextRefused, match="context validation failed with code -88") as error:
                worker._validate_execution_context()
            assert isinstance(error.value, RuntimeError)
            assert worker.initialized and worker._run_slot_grant == 1
            assert (observer.test_closes(), observer.test_destroys()) == before
            observer.test_validation(0)
            worker._validate_execution_context()
        finally:
            observer.test_validation(0)
            worker.finalize()

    @pytest.mark.parametrize("operation", ["wait", "result"])
    def test_native_wait_refusal_keeps_python_run_retryable(self, kernel_symbol_runtime, operation):
        runtime = kernel_symbol_runtime(borrowed=True)
        observer = ctypes.CDLL(str(runtime))
        native = _ChipWorker()
        native.init(str(runtime), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        owner = Worker(WorkerSpec(2, device_id=0))
        fences = []

        def wait(timeout):
            native._validate_execution_context()
            fences.append(timeout)
            return True

        owner._chip_worker = SimpleNamespace(
            _execution_environment=native._execution_environment,
            _validate_execution_context=native._validate_execution_context,
            _validate_caller_stream=native._validate_caller_stream,
            _submit_chip_run_direct=lambda *_, **kwargs: SimpleNamespace(wait=wait),
        )
        owner._lifecycle = _Lifecycle.READY
        try:
            source = Buffer.wrap(address=0x8000, nbytes=64, location=owner.device_location)
            args = TaskArgs()
            args.add_tensor(Tensor(source, shapes=(4,), dtype=DataType.FLOAT32), TensorArgType.INPUT)
            handle = owner._submit_l2_locked(3, args, CallConfig(), caller_stream=0x1234)
            run_id, keepalive = handle._run_id, handle._keepalive
            observer.test_validation(-88)
            for _ in range(2):
                with pytest.raises(ExecutionContextRefused, match="context validation failed with code -88"):
                    getattr(handle, operation)()
                assert not handle._terminal and not handle._wait_in_progress
                assert handle._run_id == run_id and handle._keepalive is keepalive
                assert run_id in owner._chip_runs and run_id in owner._chip_source_uses
                assert not owner._source_context_failed and not fences
                with pytest.raises(RuntimeError, match="in-flight or unproven"):
                    source.close()
            observer.test_validation(0)
            getattr(handle, operation)()
            assert handle.done and fences == [-1.0]
            assert not owner._chip_runs and not owner._chip_source_uses
            source.close()
            assert source.closed
        finally:
            owner._chip_runs.clear()
            owner._chip_run_touched_identities.clear()
            owner._close_chip_import_registry()
            owner._lifecycle = _Lifecycle.CLOSED
            observer.test_validation(0)
            native.finalize()

    @pytest.mark.parametrize("operation", ["malloc", "free", "copy_to", "copy_from", "device_memory_info", "flush"])
    def test_native_memory_refusal_precedes_runtime_entry(self, kernel_symbol_runtime, operation):
        runtime = kernel_symbol_runtime(borrowed=True, memory=True)
        observer = ctypes.CDLL(str(runtime))
        native = _ChipWorker()
        native.init(str(runtime), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        backing = native.malloc(16)
        host = ctypes.create_string_buffer(b"0123456789abcdef", 16)
        operations = {
            "malloc": lambda: native.malloc(16),
            "free": lambda: native.free(backing),
            "copy_to": lambda: native.copy_to(backing, ctypes.addressof(host), 16),
            "copy_from": lambda: native.copy_from(ctypes.addressof(host), backing, 16),
            "device_memory_info": native.device_memory_info,
            "flush": lambda: native.flush_diagnostics(0),
        }
        try:
            before = observer.test_memory_calls()
            observer.test_validation(-88)
            with pytest.raises(ExecutionContextRefused):
                operations[operation]()
            assert observer.test_memory_calls() == before
            observer.test_validation(0)
            operations[operation]()
            assert observer.test_memory_calls() == before + 1
        finally:
            observer.test_validation(0)
            native.finalize()

    def test_operation_lease_protects_unlisted_api_and_unwinds_refusal(self, kernel_symbol_runtime):
        runtime = kernel_symbol_runtime(borrowed=True)
        observer = ctypes.CDLL(str(runtime))
        native = _ChipWorker()
        native.init(str(runtime), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        owner = Worker(WorkerSpec(2, device_id=0))
        owner._chip_worker = native
        owner._lifecycle = _Lifecycle.READY
        try:
            observer.test_validation(-88)
            with pytest.raises(ExecutionContextRefused), owner._operation_lease("new_device_api"):
                pytest.fail("refused operation reached its body")
            assert owner._active_ops == 0 and not owner._lease_depth
            assert owner._lifecycle is _Lifecycle.READY
            # A source descriptor query owns no device-side operation.
            location = owner.device_location
            assert owner.device_location._source is location._source
            observer.test_validation(0)
            with owner._operation_lease("new_device_api"):
                assert owner._active_ops == 1
            assert owner._active_ops == 0 and not owner._lease_depth
        finally:
            owner._chip_worker = None
            owner._lifecycle = _Lifecycle.CLOSED
            observer.test_validation(0)
            native.finalize()

    @pytest.mark.parametrize("operation", ["malloc", "free", "copy_to", "copy_from", "create_buffer"])
    def test_public_memory_refusal_precedes_body(self, kernel_symbol_runtime, operation):
        runtime = kernel_symbol_runtime(borrowed=True, memory=True)
        observer = ctypes.CDLL(str(runtime))
        chip = ChipWorker()
        chip._impl.init(str(runtime), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        owner = Worker(WorkerSpec(2, device_id=0))
        owner._chip_worker = chip._impl
        owner._lifecycle = _Lifecycle.READY
        memory = owner.device_memory()
        backing = memory.malloc(16)
        host = bytearray(b"0123456789abcdef")
        operations = {
            "malloc": lambda: memory.malloc(16),
            "free": lambda: memory.free(backing),
            "copy_to": lambda: owner.copy_to(backing, host),
            "copy_from": lambda: owner.copy_from(host, backing),
            "create_buffer": lambda: owner.create_buffer(16),
        }
        try:
            before = observer.test_memory_calls()
            registered = owner._child_alloc.get(backing.identity)
            observer.test_validation(-88)
            with pytest.raises(ExecutionContextRefused):
                operations[operation]()
            assert observer.test_memory_calls() == before
            assert owner._child_alloc.get(backing.identity) is registered
            assert len(owner._child_alloc) == 1 and not owner._buffers
            assert owner._active_ops == 0 and not owner._lease_depth
            observer.test_validation(0)
            result = operations[operation]()
            if operation in ("malloc", "create_buffer"):
                assert isinstance(result, Buffer)
                if operation == "malloc":
                    memory.free(result)
                else:
                    owner.release_buffer(result)
            if operation != "free":
                memory.free(backing)
            assert not owner._child_alloc
        finally:
            observer.test_validation(0)
            owner.close()
            chip.finalize()

    def test_operation_preflight_releases_lifecycle_lock(self):
        owner = Worker(WorkerSpec(2, device_id=0))
        started = threading.Event()
        acquired = threading.Event()
        errors = []

        def contender():
            if not started.wait(5):
                errors.append("validator was not entered")
                return
            with owner._hierarchical_start_cv:
                acquired.set()

        def validate():
            started.set()
            assert acquired.wait(5), "native validation holds the lifecycle lock"

        owner._chip_worker = SimpleNamespace(_validate_execution_context=validate)
        owner._lifecycle = _Lifecycle.READY
        thread = threading.Thread(target=contender)
        thread.start()
        try:
            with owner._operation_lease("new_device_api"):
                assert owner._active_ops == 1
            assert not errors and owner._active_ops == 0
        finally:
            started.set()
            thread.join(5)
            owner._chip_worker = None
            owner._lifecycle = _Lifecycle.CLOSED
        assert not thread.is_alive()

    @pytest.mark.parametrize("operation", ["register", "register_blob", "unregister"])
    def test_native_registration_refuses_context_before_runtime_entry(self, kernel_symbol_runtime, operation):
        runtime = kernel_symbol_runtime(borrowed=True)
        observer = ctypes.CDLL(str(runtime))
        native = _ChipWorker()
        native.init(str(runtime), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        target = ChipCallable.build(signature=[], func_name="control", binary=b"\0", children=[])
        try:
            if operation == "register":

                def action():
                    native.register_callable(0, target)

                calls = observer.test_registrations
            elif operation == "register_blob":

                def action():
                    native.register_callable_from_blob(0, target.buffer_ptr())

                calls = observer.test_registrations
            else:
                native.register_callable(0, target)

                def action():
                    native.unregister_callable(0)

                calls = observer.test_unregistrations
            before = calls()
            observer.test_validation(-88)
            with pytest.raises(ExecutionContextRefused):
                action()
            assert calls() == before and native.initialized
            observer.test_validation(0)
            action()
            assert calls() == before + 1
        finally:
            observer.test_validation(0)
            native.finalize()

    @pytest.mark.parametrize("operation", ["submit", "register", "unregister", "unregister_last", "close"])
    def test_public_worker_refusal_precedes_state_commit(self, kernel_symbol_runtime, operation):
        runtime = kernel_symbol_runtime(borrowed=True)
        observer = ctypes.CDLL(str(runtime))
        native = _ChipWorker()
        native.init(str(runtime), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        admissions = []

        class ControlledSubmission:
            def __getattr__(self, name):
                return getattr(native, name)

            def _submit_chip_run_direct(self, *args, **kwargs):
                native._validate_execution_context()
                admissions.append(args)
                return SimpleNamespace(wait=lambda _timeout: True, done=lambda: True)

        chip = ChipWorker()
        chip._impl = ControlledSubmission()
        owner = Worker(WorkerSpec(2, device_id=0))
        target = ChipCallable.build(signature=[], func_name="control", binary=b"\0", children=[])
        handle = owner.register(target)
        alias = None if operation == "unregister_last" else owner.register(target)
        references = 1 if alias is None else 2
        owner._chip_worker = chip._impl
        owner._lifecycle = _Lifecycle.READY
        chip._register_callable_at_slot(owner._resolve_handle(handle).slot_id, target)
        source = Buffer.wrap(address=0x8000, nbytes=64, location=owner.device_location)
        args = TaskArgs()
        args.add_tensor(Tensor(source, shapes=(4,), dtype=DataType.FLOAT32), TensorArgType.INPUT)
        operations = {
            "submit": lambda: owner.submit(handle, args),
            "register": lambda: owner.register(target),
            "unregister": lambda: owner.unregister(handle),
            "unregister_last": lambda: owner.unregister(handle),
            "close": owner.close,
        }
        before = observer.test_registrations(), observer.test_unregistrations(), observer.test_closes()
        try:
            observer.test_validation(-88)
            for _ in range(2):
                with pytest.raises(ExecutionContextRefused):
                    operations[operation]()
                assert owner._lifecycle is _Lifecycle.READY and owner._close_completion is None
                assert owner._resolve_handle(handle).ref_count == references
                if alias is not None:
                    assert owner._resolve_handle(alias).ref_count == references
                assert not owner._source_context_failed and not admissions
                assert not owner._chip_runs and not owner._chip_source_uses
                assert not owner._chip_run_touched_identities and owner._chip_run_seq == 0
                assert owner._active_ops == 0 and not owner._lease_depth
                assert native.initialized
                assert before == (
                    observer.test_registrations(),
                    observer.test_unregistrations(),
                    observer.test_closes(),
                )
            observer.test_validation(0)
            if operation == "submit":
                owner.submit(handle, args, caller_stream=0x1234).wait()
                assert len(admissions) == 1 and not owner._chip_source_uses
            elif operation == "register":
                registered = owner.register(target)
                assert owner._resolve_handle(registered).ref_count == 3
            elif operation in ("unregister", "unregister_last"):
                owner.unregister(handle)
                if alias is None:
                    assert not owner._identity_registry and not owner._live_handles
                else:
                    assert owner._resolve_handle(alias).ref_count == 1
            else:
                owner.close()
                assert owner._lifecycle is _Lifecycle.CLOSED and not native.initialized
            source.close()
            assert source.closed
        finally:
            observer.test_validation(0)
            owner.close()
            native.finalize()

    def test_accepted_close_failure_keeps_debt_across_context_refusal(self, kernel_symbol_runtime):
        runtime = kernel_symbol_runtime(borrowed=True, finalize_failures=1)
        observer = ctypes.CDLL(str(runtime))
        chip = ChipWorker()
        chip._impl.init(str(runtime), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        owner = Worker(WorkerSpec(2, device_id=0))
        owner._chip_worker = chip._impl
        owner._lifecycle = _Lifecycle.READY
        try:
            with pytest.raises(RuntimeError, match="teardown"):
                owner.close()
            assert owner._lifecycle is _Lifecycle.CLOSED
            assert chip.initialized and not owner._cleanup_journal.empty
            attempt = owner._close_completion
            assert attempt is not None and attempt.done and attempt.error is not None
            before = observer.test_closes(), observer.test_destroys()
            observer.test_validation(-88)
            with pytest.raises(ExecutionContextRefused):
                owner.close()
            assert owner._lifecycle is _Lifecycle.CLOSED and owner._close_completion is attempt
            assert chip.initialized and not owner._cleanup_journal.empty
            assert (observer.test_closes(), observer.test_destroys()) == before
            observer.test_validation(0)
            owner.close()
            assert not chip.initialized and owner._cleanup_journal.empty
            assert owner._lifecycle is _Lifecycle.CLOSED
            with pytest.raises(RuntimeError, match="requires an initialized"):
                owner.submit(cast(Any, None))
        finally:
            observer.test_validation(0)
            owner.close()
            chip.finalize()

    @pytest.mark.parametrize("references", [1, 2])
    @pytest.mark.parametrize("operation", ["register", "unregister"])
    def test_legacy_registration_refusal_keeps_live_handles(self, kernel_symbol_runtime, operation, references):
        runtime = kernel_symbol_runtime(borrowed=True)
        observer = ctypes.CDLL(str(runtime))
        chip = ChipWorker()
        chip._impl.init(str(runtime), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        target = ChipCallable.build(signature=[], func_name="control", binary=b"\0", children=[])
        handle = chip.register_callable(target)
        alias = chip.register_callable(target) if references == 2 else None
        try:
            observer.test_validation(-88)

            def action():
                if operation == "register":
                    chip.register_callable(target)
                else:
                    chip.unregister_callable(handle)

            for _ in range(2):
                with pytest.raises(ExecutionContextRefused):
                    action()
                assert chip._resolve_handle(handle).ref_count == references
                if alias is not None:
                    assert chip._resolve_handle(alias).ref_count == references
            observer.test_validation(0)
            if operation == "register":
                registered = chip.register_callable(target)
                assert chip._resolve_handle(registered).ref_count == references + 1
            else:
                chip.unregister_callable(handle)
                if alias is None:
                    assert not chip._identity_registry and not chip._live_handles
                else:
                    assert chip._resolve_handle(alias).ref_count == 1
        finally:
            observer.test_validation(0)
            chip.finalize()

    @pytest.mark.parametrize("borrowed", [False, True])
    def test_mode_cannot_change_during_or_after_worker_lifetime(self, kernel_symbol_runtime, borrowed):
        runtime = kernel_symbol_runtime(borrowed=True)
        observer = ctypes.CDLL(str(runtime))
        worker = _ChipWorker()
        options = {"borrowed_context_generation": 77} if borrowed else {}
        incompatible = {} if borrowed else {"borrowed_context_generation": 77}
        worker.init(str(runtime), os.devnull, os.devnull, "", 0, **options)
        environment = worker._execution_environment
        before = observer.test_borrowed_inits(), observer.test_closes(), observer.test_destroys()
        try:
            with pytest.raises(RuntimeError, match="already initialized"):
                worker.init(str(runtime), os.devnull, os.devnull, "", 0, **incompatible)
            assert worker._execution_environment == environment
            assert (observer.test_borrowed_inits(), observer.test_closes(), observer.test_destroys()) == before
        finally:
            worker.finalize()
        after = observer.test_borrowed_inits(), observer.test_closes(), observer.test_destroys()
        for init_options in (options, incompatible):
            with pytest.raises(RuntimeError, match="already finalized"):
                worker.init(str(runtime), os.devnull, os.devnull, "", 0, **init_options)
        assert worker._execution_environment is None
        assert (observer.test_borrowed_inits(), observer.test_closes(), observer.test_destroys()) == after

    @pytest.mark.parametrize("borrowed", [False, True])
    def test_auto_register_refuses_older_runtime_without_changing_binding(self, kernel_symbol_runtime, borrowed):
        runtime = kernel_symbol_runtime(borrowed=True)
        worker = _ChipWorker()
        options = {"borrowed_context_generation": 77} if borrowed else {}
        worker.init(str(runtime), os.devnull, os.devnull, "", 0, **options)
        environment = worker._execution_environment
        try:
            callable_image = ChipCallable.build(signature=[], func_name="test", binary=b"\x00", children=[])
            with pytest.raises(RuntimeError, match="does not support versioned"):
                worker.register_callable(callable_image)
            worker.register_callable(0, callable_image)
            assert worker.initialized
            assert worker._execution_environment == environment
        finally:
            worker.finalize()

    def test_borrowed_init_uses_shared_binding_and_can_close(self, kernel_symbol_runtime):
        runtime = kernel_symbol_runtime(borrowed=True)
        observer = ctypes.CDLL(str(runtime))
        # Earlier cases can still hold the same module-scoped DSO open.
        inits, closes, destroys = observer.test_borrowed_inits(), observer.test_closes(), observer.test_destroys()
        worker = _ChipWorker()
        worker.init(str(runtime), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        try:
            assert worker.initialized
            assert worker._execution_environment is not None
            assert worker._run_slot_grant == 1
            assert observer.test_borrowed_inits() == inits + 1
            assert observer.test_closes() == closes
            assert observer.test_destroys() == destroys
        finally:
            worker.finalize()
        assert not worker.initialized
        assert observer.test_closes() == closes + 1
        assert observer.test_destroys() == destroys + 1
        assert worker._execution_environment is None

    def test_wrong_context_close_does_not_consume_the_binding(self, kernel_symbol_runtime):
        runtime = kernel_symbol_runtime(borrowed=True)
        observer = ctypes.CDLL(str(runtime))
        worker = _ChipWorker()
        worker.init(str(runtime), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        before_close, before_destroy = observer.test_closes(), observer.test_destroys()
        observer.test_validation(-88)
        try:
            with pytest.raises(RuntimeError, match="context validation failed with code -88"):
                worker.finalize()
            assert worker.initialized
            assert worker._run_slot_grant == 1
            assert observer.test_closes() == before_close
            assert observer.test_destroys() == before_destroy
        finally:
            observer.test_validation(0)
            worker.finalize()

    def test_failed_borrowed_close_retains_for_retry(self, kernel_symbol_runtime):
        runtime = kernel_symbol_runtime(borrowed=True, finalize_failures=1)
        observer = ctypes.CDLL(str(runtime))
        worker = _ChipWorker()
        worker.init(str(runtime), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        environment = worker._execution_environment
        with pytest.raises(RuntimeError, match="device teardown failed"):
            worker.finalize()
        assert worker.initialized
        assert worker._execution_environment == environment
        assert worker._run_slot_grant == 1
        assert observer.test_destroys() == 0
        worker.finalize()
        assert observer.test_destroys() == 1
        assert worker._execution_environment is None

    def test_failed_borrowed_init_closes_before_destroy_and_can_retry(self, kernel_symbol_runtime):
        failing = kernel_symbol_runtime(borrowed=True, init_result=-66)
        observer = ctypes.CDLL(str(failing))
        worker = _ChipWorker()
        with pytest.raises(RuntimeError, match="borrowed init failed with code -66"):
            worker.init(str(failing), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        assert not worker.initialized
        assert worker._execution_environment is None
        assert worker._run_slot_grant == 0
        assert observer.test_closes() == 1
        assert observer.test_destroys() == 1
        complete = kernel_symbol_runtime(borrowed=True)
        worker.init(str(complete), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        worker.finalize()

    def test_unsupported_borrowed_init_does_not_finalize_unclaimed_context(self, kernel_symbol_runtime):
        runtime = kernel_symbol_runtime(borrowed=True, init_result=-1001)
        observer = ctypes.CDLL(str(runtime))
        worker = _ChipWorker()
        with pytest.raises(RuntimeError, match="borrowed init failed with code -1001"):
            worker.init(str(runtime), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        assert not worker.initialized
        assert worker._run_slot_grant == 0
        assert observer.test_closes() == 0
        assert observer.test_destroys() == 1

    def test_failed_rollback_requires_explicit_finalize(self, kernel_symbol_runtime):
        failing = kernel_symbol_runtime(borrowed=True, init_result=-67, finalize_failures=1)
        observer = ctypes.CDLL(str(failing))
        worker = _ChipWorker()
        with pytest.raises(RuntimeError, match="rollback failed"):
            worker.init(str(failing), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        assert not worker.initialized
        environment = worker._execution_environment
        assert environment is not None and environment[2] == 77
        assert worker._run_slot_grant == 1
        assert observer.test_destroys() == 0
        with pytest.raises(RuntimeError, match="incomplete rollback"):
            worker.init(str(failing), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        assert worker._execution_environment == environment
        worker.finalize()
        assert worker._execution_environment is None
        assert worker._run_slot_grant == 0
        assert observer.test_destroys() == 1

    @pytest.mark.parametrize(
        "options",
        [
            {"borrowed_context_generation": 0},
            {"sim_context_path": "not-a-simulator"},
            {"sdma_warmup_path": "not-a-warmup"},
        ],
    )
    def test_unsupported_policy_is_rejected_before_loading(self, options):
        options = {"borrowed_context_generation": 77, **options}
        worker = _ChipWorker()
        with pytest.raises(ValueError):
            worker.init("not-a-runtime", os.devnull, os.devnull, "", 0, **options)
        assert not worker.initialized
        assert worker._run_slot_grant == 0

    def test_borrowed_init_rejects_removed_sdma_option(self):
        worker = _ChipWorker()
        with pytest.raises(TypeError):
            worker.init(
                "not-a-runtime", os.devnull, os.devnull, "", 0, borrowed_context_generation=77, enable_sdma=True
            )
        assert not worker.initialized

    @pytest.mark.parametrize("budget", [0, 4096])
    @pytest.mark.parametrize("manage", [False, True])
    def test_borrowed_workspace_policy_uses_existing_report(self, kernel_symbol_runtime, budget, manage):
        runtime = kernel_symbol_runtime(borrowed=True, workspace=True)
        worker = _ChipWorker()
        try:
            worker.init(
                str(runtime),
                os.devnull,
                os.devnull,
                "",
                0,
                borrowed_context_generation=77,
                workspace_budget_bytes=budget,
                manage_workspace=manage,
            )
            status, report = worker.workspace_report()
            assert status == "available"
            assert report["budget_enforced"] == bool(budget)
            assert report["limit_bytes"] == budget
        finally:
            worker.finalize()

    def test_older_runtime_is_refused_before_context_creation(self, kernel_symbol_runtime):
        runtime = kernel_symbol_runtime()
        observer = ctypes.CDLL(str(runtime))
        worker = _ChipWorker()
        before_destroy = observer.test_destroys()
        with pytest.raises(RuntimeError, match="requires native caller ordering"):
            worker.init(str(runtime), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        assert not worker.initialized
        assert worker._run_slot_grant == 0
        assert observer.test_destroys() == before_destroy
        worker.init(str(runtime), os.devnull, os.devnull, "", 0)
        worker.finalize()


class TestChipWorkerStateMachine:
    def test_initial_state(self):
        worker = _ChipWorker()
        assert worker.initialized is False
        assert worker.device_id == -1

    def test_finalize_idempotent(self):
        worker = _ChipWorker()
        worker.finalize()
        worker.finalize()
        assert worker.initialized is False

    def test_init_after_finalize_raises(self):
        worker = _ChipWorker()
        worker.finalize()
        with pytest.raises(RuntimeError, match="finalized"):
            worker.init("/nonexistent/libfoo.so", "/dev/null", "/dev/null", "", device_id=0)

    def test_init_with_nonexistent_lib_raises(self):
        worker = _ChipWorker()
        with pytest.raises(RuntimeError, match="dlopen"):
            worker.init("/nonexistent/libfoo.so", "/dev/null", "/dev/null", "", device_id=0)

    def test_init_with_negative_device_id_raises(self):
        worker = _ChipWorker()
        with pytest.raises(RuntimeError, match="device_id"):
            worker.init("/nonexistent/libfoo.so", "/dev/null", "/dev/null", "", -1)

    def test_register_callable_before_init_raises(self):
        from _task_interface import ChipCallable  # noqa: PLC0415

        worker = _ChipWorker()
        callable_obj = ChipCallable.build(signature=[], func_name="test", binary=b"\x00", children=[])
        with pytest.raises(RuntimeError, match="not initialized"):
            worker.register_callable(0, callable_obj)

    def test_register_callable_from_blob_before_init_raises(self):
        # The from_blob overload shares the underlying ChipWorker::register_callable
        # entrypoint with the typed overload, so it must enforce the same
        # initialization guard. This protects the dynamic-register IPC handler
        # (which is the sole caller) from silently no-op'ing on a stale worker.
        from _task_interface import ChipCallable  # noqa: PLC0415

        worker = _ChipWorker()
        callable_obj = ChipCallable.build(signature=[], func_name="test", binary=b"\x00", children=[])
        with pytest.raises(RuntimeError, match="not initialized"):
            worker.register_callable_from_blob(0, callable_obj.buffer_ptr())

    def test_run_before_init_raises(self):
        from _task_interface import ChipStorageTaskArgs  # noqa: PLC0415

        worker = _ChipWorker()
        config = CallConfig()
        args = ChipStorageTaskArgs()
        with pytest.raises(RuntimeError, match="not initialized"):
            worker.run(0, args, config)

    def test_unregister_callable_before_init_raises(self):
        worker = _ChipWorker()
        with pytest.raises(RuntimeError, match="not initialized"):
            worker.unregister_callable(0)

    # Every nonce the chip child can hand a submission. A caster expecting text
    # rejects the three byte strings outright, and `None` is the absent case
    # the binding's own default covers.
    _NONCE_CASES = (
        None,
        b"",
        # urandom output, so the nonce is neither text nor NUL-free.
        b"\x00\xff\x80\x01\xfe\x7f\x00\x2a",
        b"\xc3\x28\x00\x00\xed\xa0\x80\xff",
        # Wrong length states nothing rather than being padded, and is still a
        # legal argument.
        b"\x01\x02\x03",
    )

    @staticmethod
    def _submission_arguments(nonce):
        """One uninitialized worker and the arguments a submission takes.

        Slot 0 is the only slot the default `PipelineContract` admits — its
        `pipeline_depth` is 1 — so a wider slot would be refused by the lease
        check that runs before the lane is ever consulted, and the case would
        prove nothing about the nonce.
        """
        from _task_interface import ChipStorageTaskArgs  # noqa: PLC0415

        provenance = {} if nonce is None else {"owner_instance_id": nonce}
        return _ChipWorker(), ChipStorageTaskArgs(), CallConfig(), provenance

    # The two entry points are asserted in separate cases on purpose: one
    # covering both would stop at the first failure and leave the other route
    # unexercised, which is how a text-only caster survived on the staged side.
    @pytest.mark.parametrize("nonce", _NONCE_CASES)
    def test_the_serial_materialized_entry_takes_an_arbitrary_byte_nonce(self, nonce):
        # Reaching the lane's own guard proves the argument converted; a caster
        # expecting text fails before it with a TypeError, which is what this
        # match distinguishes.
        worker, args, config, provenance = self._submission_arguments(nonce)

        with pytest.raises(RuntimeError, match="run lane is not initialized"):
            worker.run_materialized(
                0, args, config, pipeline_slot=0, pipeline_generation=2, run_id=17, dispatch_id=41, **provenance
            )

    @pytest.mark.parametrize("nonce", _NONCE_CASES)
    def test_the_staged_materialized_entry_takes_an_arbitrary_byte_nonce(self, nonce):
        worker, args, config, provenance = self._submission_arguments(nonce)

        with pytest.raises(RuntimeError, match="run lane is not initialized"):
            worker._submit_chip_run_materialized(0, args, config, 0, 2, 17, 41, 0, 1, False, **provenance)


# ============================================================================
# Python-level ChipWorker wrapper tests
# ============================================================================


class TestChipWorkerPython:
    @pytest.mark.parametrize("name", ["pipeline_depth", "runtime_slot_count", "admissible_run_resource_sets"])
    def test_internal_slot_accounting_is_not_public(self, name):
        assert not hasattr(ChipWorker, name)
        assert not hasattr(_ChipWorker, name)

    def test_import(self):
        from simpler.task_interface import (  # noqa: PLC0415
            CallConfig as PyCallConfig,  # pyright: ignore[reportAttributeAccessIssue]
        )
        from simpler.task_interface import ChipWorker  # noqa: PLC0415  # pyright: ignore[reportAttributeAccessIssue]

        worker = ChipWorker()
        assert worker.initialized is False
        assert isinstance(PyCallConfig(), CallConfig)

    def test_public_wrapper_uses_handle_and_private_slot(self):
        from _task_interface import ChipCallable, ChipStorageTaskArgs  # noqa: PLC0415
        from simpler.callable_identity import CallableHandle  # noqa: PLC0415
        from simpler.task_interface import ChipWorker  # noqa: PLC0415  # pyright: ignore[reportAttributeAccessIssue]

        class FakeImpl:
            initialized = True
            device_id = 0

            def __init__(self):
                self.prepared = []
                self.runs = []
                self.unregistered = []
                self.aicpu_dlopen_count = 0
                self.host_dlopen_count = 0

            def _validate_execution_context(self):
                pass

            def register_callable(self, slot, callable_obj):
                self.prepared.append((slot, callable_obj))

            def run(self, slot, args, config):
                self.runs.append((slot, args, config))

            def unregister_callable(self, slot):
                self.unregistered.append(slot)

        worker = ChipWorker()
        fake = FakeImpl()
        worker._impl = fake
        callable_obj = ChipCallable.build(signature=[], func_name="test", binary=b"\x00", children=[])

        first = worker.register_callable(callable_obj)
        second = worker.register_callable(callable_obj)

        assert isinstance(first, CallableHandle)
        assert not isinstance(first, int)
        assert first.hashid == second.hashid
        assert fake.prepared == [(0, callable_obj)]

        args = ChipStorageTaskArgs()
        # run() returns None now; verify dispatch via the recorded call.
        assert worker.run(first, args, CallConfig()) is None
        assert fake.runs[0][0] == 0

        worker.unregister_callable(first)
        assert fake.unregistered == []
        worker.unregister_callable(second)
        assert fake.unregistered == [0]

    def test_public_wrapper_rejects_raw_slot_run(self):
        from _task_interface import ChipStorageTaskArgs  # noqa: PLC0415
        from simpler.task_interface import ChipWorker  # noqa: PLC0415  # pyright: ignore[reportAttributeAccessIssue]

        worker = ChipWorker()
        with pytest.raises(TypeError, match="CallableHandle returned by ChipWorker.register_callable"):
            worker.run(0, ChipStorageTaskArgs(), CallConfig())  # pyright: ignore[reportArgumentType]

    def test_public_wrapper_rejects_cross_thread_finalize(self):
        from simpler.task_interface import ChipWorker  # noqa: PLC0415  # pyright: ignore[reportAttributeAccessIssue]

        class FakeImpl:
            initialized = True
            device_id = 0

            def finalize(self):
                raise AssertionError("foreign thread reached native finalize")

        worker = ChipWorker()
        worker._impl = FakeImpl()
        worker._init_owner_thread = threading.current_thread()
        result = []

        def finalize_from_foreign_thread():
            try:
                worker.finalize()
            except BaseException as exc:  # noqa: BLE001
                result.append(exc)

        thread = threading.Thread(target=finalize_from_foreign_thread)
        thread.start()
        thread.join()

        assert len(result) == 1 and isinstance(result[0], RuntimeError)
        assert "thread that called ChipWorker.init" in str(result[0])

    def test_public_wrapper_rejects_finalize_during_init(self):
        from simpler.task_interface import ChipWorker  # noqa: PLC0415  # pyright: ignore[reportAttributeAccessIssue]

        class FakeImpl:
            initialized = False
            device_id = 0

            def finalize(self):
                raise AssertionError("finalize ran while init was in progress")

        worker = ChipWorker()
        worker._impl = FakeImpl()
        worker._init_in_progress = True
        with pytest.raises(RuntimeError, match=r"while ChipWorker\.init\(\) is in progress"):
            worker.finalize()

    def test_public_wrapper_flush_failure_does_not_skip_finalize_cleanup(self, monkeypatch, capsys):
        import simpler.task_interface as task_interface_mod  # noqa: PLC0415
        from _task_interface import ChipCallable  # noqa: PLC0415
        from simpler.task_interface import ChipWorker  # noqa: PLC0415  # pyright: ignore[reportAttributeAccessIssue]

        finalized = []

        class FakeImpl:
            initialized = True
            device_id = 0

            def finalize(self):
                finalized.append(True)

        def fail_flush(_timeout_ms):
            raise RuntimeError("injected host-log flush failure")

        worker = ChipWorker()
        worker._impl = FakeImpl()
        worker._callable_registry[0] = ChipCallable.build(signature=[], func_name="test", binary=b"\x00", children=[])
        worker._identity_registry[b"digest"] = object()
        worker._live_handles[1] = b"digest"
        monkeypatch.setattr(task_interface_mod, "_flush_host_log", fail_flush)

        worker.finalize()

        assert finalized == [True]
        assert worker._callable_registry == {}
        assert worker._identity_registry == {}
        assert worker._live_handles == {}
        expected_warning = (
            "WARNING: host-log flush failed during ChipWorker.finalize(): injected host-log flush failure"
        )
        assert expected_warning in capsys.readouterr().err

    def test_public_wrapper_keeps_registries_when_native_finalize_fails(self):
        from _task_interface import ChipCallable  # noqa: PLC0415
        from simpler.task_interface import ChipWorker  # noqa: PLC0415  # pyright: ignore[reportAttributeAccessIssue]

        class FakeImpl:
            initialized = True
            device_id = 0

            def finalize(self):
                raise RuntimeError("injected device teardown failure")

        worker = ChipWorker()
        worker._impl = FakeImpl()
        worker._callable_registry[0] = ChipCallable.build(signature=[], func_name="test", binary=b"\x00", children=[])
        worker._identity_registry[b"digest"] = object()
        worker._live_handles[1] = b"digest"

        with pytest.raises(RuntimeError, match="injected device teardown failure"):
            worker.finalize()

        # The registries name what the native side still holds. A teardown that
        # did not complete leaves those resources alive, so dropping the
        # registries would hide them from a retry and from the caller.
        assert list(worker._callable_registry) == [0]
        assert list(worker._identity_registry) == [b"digest"]
        assert worker._live_handles == {1: b"digest"}

    def test_public_wrapper_flush_timeout_is_reported_with_loss_counters(self, monkeypatch, capsys):
        import simpler.task_interface as task_interface_mod  # noqa: PLC0415
        from simpler.task_interface import ChipWorker  # noqa: PLC0415  # pyright: ignore[reportAttributeAccessIssue]

        class FakeImpl:
            initialized = True
            device_id = 0

            def finalize(self):
                pass

        worker = ChipWorker()
        worker._impl = FakeImpl()
        monkeypatch.setattr(task_interface_mod, "_flush_host_log", lambda _timeout_ms: False)
        monkeypatch.setattr(task_interface_mod, "_host_log_pending_records", lambda: 7)
        monkeypatch.setattr(task_interface_mod, "_host_log_dropped_records", lambda: 3)

        worker.finalize()

        warning = capsys.readouterr().err
        assert "host-log flush timed out after 1000 ms during ChipWorker.finalize()" in warning
        assert "pending_records=7, dropped_records=3" in warning
        assert "accepted records may be lost" in warning


# ============================================================================
# Mailbox CallConfig wire round-trip
# ============================================================================


class TestMailboxConfigRoundtrip:
    @pytest.mark.parametrize("enable_core_swimlane", [False, True])
    def test_config_roundtrip(self, enable_core_swimlane):
        # Guards the worker mailbox ABI: pack a CallConfig with _CFG_FMT, then
        # decode it with _read_config_from_mailbox and assert every field
        # survives. Catches field-order / offset drift in the packed layout
        # before it surfaces as a forked-worker failure.
        from simpler.worker import (  # noqa: PLC0415  # pyright: ignore[reportAttributeAccessIssue]
            _CFG_FMT,
            _OFF_CONFIG,
            Worker,
            _read_config_from_mailbox,
        )

        cfg = CallConfig()
        cfg.enable_chip_swimlane = 3
        cfg.enable_core_swimlane = enable_core_swimlane
        cfg.core_swimlane_ring_size_mib = 128 if enable_core_swimlane else 0
        cfg.calendar_pgo_mode = "graph_only"
        cfg.enable_dump_args = 2
        cfg.enable_pmu = 5
        cfg.enable_dep_gen = True
        cfg.enable_scope_stats = True
        cfg.output_prefix = "/tmp/out"

        buf = bytearray(_OFF_CONFIG + _CFG_FMT.size)
        _CFG_FMT.pack_into(
            buf,
            _OFF_CONFIG,
            cfg.enable_chip_swimlane,
            int(cfg.enable_core_swimlane),
            int(cfg.enable_dump_args),
            cfg.enable_pmu,
            int(cfg.enable_dep_gen),
            int(cfg.enable_scope_stats),
            cfg.core_swimlane_ring_size_mib,
            cfg.calendar_pgo_mode,
            cfg.output_prefix.encode(),
        )

        assert _CFG_FMT.size == 1056
        assert struct.unpack_from("=i", buf, _OFF_CONFIG + 24) == (cfg.core_swimlane_ring_size_mib,)
        assert struct.unpack_from("=i", buf, _OFF_CONFIG + 28) == (cfg.calendar_pgo_mode,)
        assert buf[_OFF_CONFIG + 32 : _OFF_CONFIG + 41] == b"/tmp/out\0"
        decoded = _read_config_from_mailbox(memoryview(buf))
        assert decoded.enable_chip_swimlane == 3
        assert decoded.enable_core_swimlane is enable_core_swimlane
        assert decoded.core_swimlane_ring_size_mib == cfg.core_swimlane_ring_size_mib
        assert decoded.calendar_pgo_mode == 1
        assert decoded.enable_dump_args == 2
        assert decoded.enable_pmu == 5
        assert decoded.enable_dep_gen is True
        assert decoded.enable_scope_stats is True
        assert decoded.output_prefix == "/tmp/out"
        ranked = _read_config_from_mailbox(memoryview(buf), chip_rank=2, capture_index=7)
        assert ranked.output_prefix == "/tmp/out/rank2/d7"

        level_worker = Worker(WorkerSpec(3))
        level_worker._topology_worker_id = 5
        nested = _read_config_from_mailbox(
            memoryview(buf),
            chip_rank=2,
            capture_index=7,
            level_worker=level_worker,
        )
        assert nested.output_prefix == "/tmp/out/node5/rank2/d7"

    def test_level_directory_needs_both_a_prefix_and_parent_identity(self):
        from simpler.worker import Worker, _level_capture_prefix  # noqa: PLC0415

        unattached = Worker(WorkerSpec(3))
        attached = Worker(WorkerSpec(3))
        attached._topology_worker_id = 4

        assert _level_capture_prefix("/tmp/out", unattached) == "/tmp/out"
        assert _level_capture_prefix("", attached) == ""
        assert _level_capture_prefix("/tmp/out", attached) == "/tmp/out/node4"

    def test_rank_directory_covers_every_diagnostic(self):
        # rankN/dN separates one ChipWorker child's artifacts from its siblings',
        # which every diagnostic needs.
        from simpler.worker import (  # noqa: PLC0415  # pyright: ignore[reportAttributeAccessIssue]
            _CFG_FMT,
            _OFF_CONFIG,
            _read_config_from_mailbox,
        )

        def decode(**flags):
            cfg = CallConfig()
            cfg.output_prefix = "/tmp/out"
            for name, value in flags.items():
                setattr(cfg, name, value)
            buf = bytearray(_OFF_CONFIG + _CFG_FMT.size)
            _CFG_FMT.pack_into(
                buf,
                _OFF_CONFIG,
                cfg.enable_chip_swimlane,
                int(cfg.enable_core_swimlane),
                int(cfg.enable_dump_args),
                cfg.enable_pmu,
                int(cfg.enable_dep_gen),
                int(cfg.enable_scope_stats),
                cfg.core_swimlane_ring_size_mib,
                cfg.calendar_pgo_mode,
                cfg.output_prefix.encode(),
            )
            return _read_config_from_mailbox(memoryview(buf), chip_rank=1, capture_index=0)

        dep_gen_only = decode(enable_dep_gen=True)
        assert dep_gen_only.output_prefix == "/tmp/out/rank1/d0"
        swimlane = decode(enable_chip_swimlane=4)
        assert swimlane.output_prefix == "/tmp/out/rank1/d0"

        # No diagnostic at all: nothing is written below output_prefix, so the
        # child leaves the case root alone.
        assert decode().output_prefix == "/tmp/out"

    def test_dispatch_identity_sidecar_uses_parent_dag_slot(self, tmp_path):
        from simpler.worker import (  # noqa: PLC0415  # pyright: ignore[reportAttributeAccessIssue]
            _write_dispatch_identity_sidecar,
        )

        _write_dispatch_identity_sidecar(
            str(tmp_path),
            frame_identity=(17, 1, 23, 41, 5, 2, 4),
            chip_rank=2,
            capture_index=7,
            callable_digest=b"\xab" * 32,
            owner_instance_id=b"\x0f\x1e\x2d\x3c\x4b\x5a\x69\x78",
        )

        identity = json.loads((tmp_path / "dispatch_identity.json").read_text())
        assert identity == {
            "schema_version": 1,
            "run_id": 17,
            "task_slot": 5,
            "group_index": 2,
            "group_size": 4,
            # The writer runs in the ChipWorker child, so this is that child's
            # own pid — the one whose `host.<pid>.log` brackets the capture.
            "host_pid": os.getpid(),
            "chip_rank": 2,
            "local_capture_index": 7,
            "endpoint_dispatch_id": 41,
            "pipeline_slot": 1,
            "pipeline_generation": 23,
            "callable_digest": "ab" * 32,
            # The pairing namespace a retained artifact is matched in. Hex,
            # because the nonce is urandom output and JSON carries no bytes.
            "owner_instance_id": "0f1e2d3c4b5a6978",
        }


def _shareable_acl(tmp_path, fabric):
    source = tmp_path / "acl.c"
    source.write_text(
        "#include <stdlib.h>\n"
        "int aclInit(const char *s) { return 0; }\n"
        "int aclrtGetDevice(int *d) { *d = 4; return 0; }\n"
        "static void *context = (void *)1;\n"
        "int aclrtGetCurrentContext(void **c) { *c = context; return 0; }\n"
        "int aclrtSetCurrentContext(void *c) { context = c; return 0; }\n"
        f"#define HAS_FABRIC {int(fabric)}\n"
        """
        #include <stdint.h>
        #include <string.h>
        static int attempts, ipc_exports, frees, failed, allocations;
        int allocation_count(void) { return allocations; }
        int v2_attempts(void) { return attempts; }
        int ipc_count(void) { return ipc_exports; }
        int free_count(void) { return frees; }
        static int fabric(void) { return HAS_FABRIC && !failed; }
        int aclrtMemImportFromShareableHandleV2(void) { abort(); }
        int aclrtGetDeviceInfo(int device, int attr, int64_t *pod) {
            if (device != 4 || attr != 405) abort();
            if (!HAS_FABRIC) return 207000;
            *pod = 1;
            return 0;
        }
        int aclrtMemGetAllocationGranularity(int *prop, int mode, size_t *result) {
            if (prop[0] || prop[1] || prop[2] != (fabric() ? 4 : 5) || prop[3] != 4 || prop[4] != 1 || mode) abort();
            *result = 2097152;
            return 0;
        }
        int aclrtMallocPhysical(void **out, size_t bytes, int *prop, uint64_t flags) {
            ++allocations;
            size_t expected;
            aclrtMemGetAllocationGranularity(prop, 0, &expected);
            if (bytes != expected || flags) abort();
            *out = (void *)0x55;
            return 0;
        }
        int aclrtReserveMemAddress(void **out, size_t bytes, size_t align, void *hint, uint64_t flags) {
            if (bytes != 2097152 || flags != fabric()) abort();
            *out = (void *)0x100000;
            return 0;
        }
        int aclrtMapMem(void *base, size_t bytes, size_t off, void *handle, uint64_t flags) { return 0; }
        int aclrtMemExportToShareableHandle(void *handle, int type, uint64_t flags, uint64_t *out) {
            if (fabric() || flags != 1 || type) abort();
            if (attempts && !frees) abort();
            ++ipc_exports;
            *out = 9;
            return 0;
        }
        int aclrtMemExportToShareableHandleV2(void *handle, uint64_t flags, int type, void *out) {
            if (!fabric() || flags != 1 || type != 2 || handle != (void *)0x55) abort();
            ++attempts;
            if (getenv("EXPORT_RC")) {
                failed = 1;
                return atoi(getenv("EXPORT_RC"));
            }
            memset(out, 42, 128);
            return 0;
        }
        int aclrtUnmapMem(void *base) { return 0; }
        int aclrtReleaseMemAddress(void *base) { return 0; }
        int aclrtFreePhysical(void *handle) { ++frees; return 0; }
        int aclrtSetDevice(void) { abort(); }
        int aclrtMemcpy(void) { abort(); }
        int aclrtMemSetAccess(void) { abort(); }
        int aclrtMemImportFromShareableHandle(void) { abort(); }
        """
    )
    library = tmp_path / "libascendcl.so"
    # Resolve the binding's dlopen("libascendcl.so") to the same preloaded stub.
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-Wl,-soname,libascendcl.so", str(source), "-o", str(library)], check=True
    )
    return library


@pytest.mark.skipif(sys.platform != "linux", reason="requires ELF interposition")
def test_unconfirmed_barrier_blocks_shareable_allocation(tmp_path, kernel_symbol_runtime):
    library = _shareable_acl(tmp_path, False)
    runtime = kernel_symbol_runtime(borrowed=True, shared_storage=True, comm_admission=True)
    program = r"""
import ctypes, os, sys
import _task_interface as native
import pytest
worker = native._ChipWorker()
worker.init(sys.argv[1], os.devnull, os.devnull, "", device_id=4, borrowed_context_generation=77)
comm = worker.comm_init(0, 1, sys.argv[2])
with pytest.raises(RuntimeError, match="comm_barrier failed"):
    worker.comm_barrier(comm)
assert not worker.communication_cleanup_confirmed()
with pytest.raises(RuntimeError, match="communication cleanup is unconfirmed"):
    worker._malloc_shareable(4096)
acl = ctypes.CDLL(os.environ["LD_PRELOAD"])
assert (acl.allocation_count(), acl.ipc_count(), acl.free_count()) == (0, 0, 0)
# This terminal Worker intentionally keeps its context until process exit.
os._exit(0)
"""
    subprocess.run(
        [sys.executable, "-c", program, str(runtime), str(tmp_path / "root")],
        env=dict(os.environ, LD_PRELOAD=str(library)),
        check=True,
        timeout=30,
    )


@pytest.mark.skipif(sys.platform != "linux", reason="requires ELF interposition")
@pytest.mark.parametrize("fabric", [False, True])
def test_shareable_buffer_in_current_borrowed_context(tmp_path, kernel_symbol_runtime, fabric):
    library = _shareable_acl(tmp_path, fabric)
    runtime = kernel_symbol_runtime(borrowed=True, shared_storage=True)
    program = r"""
import ctypes, os, sys
import _task_interface as native
import pytest
worker = native._ChipWorker()
worker.init(sys.argv[1], os.devnull, os.devnull, "", device_id=4, borrowed_context_generation=77)
runtime = ctypes.CDLL(sys.argv[1])
runtime.test_validation(-88)
with pytest.raises(native.ExecutionContextRefused):
    worker._malloc_shareable(4096)
runtime.test_validation(0)
allocation = worker._malloc_shareable(4096)
assert allocation.superpod_id == int(sys.argv[2])
worker.free(allocation.device_addr)
worker.finalize()
assert ctypes.CDLL(os.environ["LD_PRELOAD"]).free_count() == 1
"""
    subprocess.run(
        [sys.executable, "-c", program, str(runtime), "1" if fabric else "-1"],
        env=dict(os.environ, LD_PRELOAD=str(library)),
        check=True,
    )


@pytest.mark.skipif(sys.platform != "linux", reason="requires ELF interposition")
@pytest.mark.parametrize(
    ("status", "rollback_error", "required", "ipc"),
    [
        (200001, False, False, True),
        (200006, False, False, True),
        (207000, False, False, True),
        (207000, True, False, False),
        (107002, False, False, False),
        (207000, False, True, False),
        (None, False, True, False),
    ],
)
def test_fabric_fallback_requires_unsupported_and_complete_rollback(
    tmp_path, kernel_symbol_runtime, status, rollback_error, required, ipc
):
    library = _shareable_acl(tmp_path, status is not None)
    runtime = kernel_symbol_runtime(shared_storage=True)
    program = r"""
import ctypes, os, sys
import _task_interface as native
acl = ctypes.CDLL(os.environ["LD_PRELOAD"])
baseline = set(native._region_vmm_test_live_handles())
worker = native._ChipWorker()
worker.init(sys.argv[1], os.devnull, os.devnull, "", device_id=4)
rollback_error, required, ipc = map(int, sys.argv[2:])
if rollback_error:
    native._region_vmm_test_fail_stage("unmap", "before")
try:
    worker._malloc_shareable(4096, require_fabric=bool(required))
except RuntimeError as error:
    # The stub deliberately rejects adoption after an otherwise successful IPC fallback.
    expected = "rollback retained" if rollback_error else ("adoption" if ipc else "107002")
    assert ("Fabric required" if required else expected) in str(error), str(error)
else:
    raise AssertionError("stub must reject adoption")
assert acl.v2_attempts() == int(os.environ["EXPORT_RC"] != "None") and acl.ipc_count() == ipc
worker.finalize()
assert acl.free_count() == acl.v2_attempts() + ipc
assert set(native._region_vmm_test_live_handles()) == baseline
"""
    subprocess.run(
        [sys.executable, "-c", program, str(runtime), str(int(rollback_error)), str(int(required)), str(int(ipc))],
        env=dict(os.environ, LD_PRELOAD=str(library), EXPORT_RC=str(status)),
        check=True,
    )


@pytest.mark.skipif(sys.platform != "linux", reason="requires ELF interposition")
@pytest.mark.parametrize(
    ("acquire", "release"),
    [
        ("physical_alloc", "physical_free"),
        ("va_reserve", "va_release"),
        ("map", "unmap"),
        ("export", "unmap"),
        ("adopt", "unmap"),
        ("adopt", "va_release"),
        ("adopt", "physical_free"),
    ],
)
@pytest.mark.parametrize("fabric", [False, True])
def test_source_allocation_rollback_is_owned_until_close(tmp_path, kernel_symbol_runtime, acquire, release, fabric):
    """Run the real native allocation helper and Worker finalizer, with fake VMM driver calls."""
    library = _shareable_acl(tmp_path, fabric)
    runtime = kernel_symbol_runtime(shared_storage=True)
    program = r"""
import os, sys, ctypes
import _task_interface as native
runtime, acquire, release = sys.argv[1:]
baseline = set(native._region_vmm_test_live_handles())
worker = native._ChipWorker()
worker.init(runtime, os.devnull, os.devnull, "", device_id=4)
try:
    if acquire != "adopt":
        native._region_vmm_test_fail_stage(acquire, "after")
    native._region_vmm_test_fail_stage(release, "before")
    try:
        worker._malloc_shareable(4096)
    except RuntimeError as error:
        assert ("adoption" if acquire == "adopt" else acquire) in str(error), str(error)
        assert "rollback retained by Worker" in str(error), str(error)
        assert release in str(error), str(error)
    else:
        raise AssertionError("injected allocation failure was not reported")
    assert set(native._region_vmm_test_live_handles()) != baseline
    if acquire == "adopt" and release == "unmap":
        native._region_vmm_test_fail_stage(release, "before")
        try:
            worker.finalize()
        except RuntimeError as error:
            assert "pending storage cleanup" in str(error), str(error)
        else:
            raise AssertionError("failed close silently discarded pending storage")
        assert set(native._region_vmm_test_live_handles()) != baseline
    acl = ctypes.CDLL(os.environ["LD_PRELOAD"])
    acl.aclrtSetCurrentContext(ctypes.c_void_p(2))
    import pytest
    with pytest.raises(RuntimeError, match="pending storage cleanup"):
        worker.finalize()
    ctx = ctypes.c_void_p()
    acl.aclrtGetCurrentContext(ctypes.byref(ctx))
    assert ctx.value == 2 and set(native._region_vmm_test_live_handles()) != baseline
    acl.aclrtSetCurrentContext(ctypes.c_void_p(1))
    worker.finalize()
    assert set(native._region_vmm_test_live_handles()) == baseline
    operations = native._region_vmm_test_issued_ops()
    for stage in ("unmap", "va_release", "physical_free"):
        assert operations.count(stage) <= 1, operations
finally:
    worker.finalize()
"""
    result = subprocess.run(
        [sys.executable, "-c", program, str(runtime), acquire, release],
        env=dict(os.environ, LD_PRELOAD=str(library)),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
