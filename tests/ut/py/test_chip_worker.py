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
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from _task_interface import CallConfig, RuntimeEnv, _ChipWorker  # pyright: ignore[reportMissingImports]
from simpler.buffer import Buffer
from simpler.task_interface import (
    ArgDirection,
    ChipCallable,
    ChipWorker,
    DataType,
    ExecutionContextRefused,
    TaskArgs,
    Tensor,
    TensorArgType,
)
from simpler.worker import Worker, _Lifecycle

# ============================================================================
# CallConfig tests
# ============================================================================


class TestCallConfig:
    def test_defaults(self):
        config = CallConfig()
        # 0 is the "auto" sentinel for the per-architecture runtime default.
        assert config.aicpu_thread_num == 0
        assert config.enable_chip_swimlane == 0
        assert config.enable_dump_args == 0
        assert config.enable_pmu == 0
        assert config.enable_dep_gen is False

    def test_setters(self):
        # enable_chip_swimlane accepts both an int perf_level (0-4) and a Python
        # bool. `True` maps to level 4 (preserves the pre-perf_level "fully on"
        # semantics for legacy callers); explicit ints select a specific level.
        config = CallConfig()
        config.aicpu_thread_num = 4
        config.enable_chip_swimlane = True
        assert config.aicpu_thread_num == 4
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
        # Ring sizing only shows in repr when set.
        assert "ring_heap" not in r

    def test_runtime_env_defaults_and_roundtrip(self):
        config = CallConfig()
        # Each resource reads back as a 4-entry list; unset = all zeros.
        assert config.runtime_env.ring_task_window == [0, 0, 0, 0]
        assert config.runtime_env.ring_heap == [0, 0, 0, 0]
        assert config.runtime_env.ring_dep_pool == [0, 0, 0, 0]
        # A scalar broadcasts to every ring...
        config.runtime_env.ring_task_window = 64
        assert config.runtime_env.ring_task_window == [64, 64, 64, 64]
        # ...a list sizes each scope-depth ring independently.
        config.runtime_env.ring_task_window = [16, 32, 128, 256]
        config.runtime_env.ring_heap = [
            10 * 1024 * 1024,
            64 * 1024 * 1024,
            1536 * 1024 * 1024,
            4 * 1024 * 1024 * 1024,
        ]
        config.runtime_env.ring_dep_pool = [64, 128, 256, 512]
        assert config.runtime_env.ring_task_window == [16, 32, 128, 256]
        assert config.runtime_env.ring_heap == [
            10 * 1024 * 1024,
            64 * 1024 * 1024,
            1536 * 1024 * 1024,
            4 * 1024 * 1024 * 1024,
        ]
        assert config.runtime_env.ring_dep_pool == [64, 128, 256, 512]
        config.validate()
        r = repr(config)
        assert "runtime_env.ring_task_window=[16, 32, 128, 256]" in r
        assert "runtime_env.ring_dep_pool=[64, 128, 256, 512]" in r

    def test_runtime_env_whole_object_assignment(self):
        re = RuntimeEnv()
        re.ring_heap = 1024  # scalar broadcasts to every ring
        config = CallConfig()
        config.runtime_env = re
        assert config.runtime_env.ring_heap == [1024, 1024, 1024, 1024]

        re2 = RuntimeEnv()
        re2.ring_heap = [1024, 2048, 3072, 4096]  # per-ring list
        config.runtime_env = re2
        assert config.runtime_env.ring_heap == [1024, 2048, 3072, 4096]

    def test_runtime_env_per_ring_length_validation(self):
        config = CallConfig()
        with pytest.raises(ValueError):
            config.runtime_env.ring_task_window = [16, 32, 64]  # must be exactly 4 entries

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
        config = CallConfig()
        setattr(config.runtime_env, field, value)
        with pytest.raises(ValueError):
            config.validate()

    def test_runtime_env_per_ring_validate_rejects(self):
        config = CallConfig()
        config.runtime_env.ring_task_window = [16, 32, 48, 64]  # 48 not a power of 2
        with pytest.raises(ValueError):
            config.validate()

        config = CallConfig()
        config.runtime_env.ring_heap = [1024, 512, 2048, 4096]  # 512 below min 1024
        with pytest.raises(ValueError):
            config.validate()

        config = CallConfig()
        config.runtime_env.ring_dep_pool = [4, 8, 2**31, 16]  # 2**31 above INT32_MAX
        with pytest.raises(ValueError):
            config.validate()


# ============================================================================
# ChipWorker state machine tests
# ============================================================================


_KERNEL_LIFECYCLE_SYMBOLS = (
    "simpler_kernel_mode_init",
    "simpler_kernel_mode_prepare_callable",
    "simpler_kernel_mode_launch",
)


@pytest.fixture(scope="module")
def kernel_symbol_runtime(tmp_path_factory):
    """Build real DSOs with a selectable kernel capability and export surface."""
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
        simpler_finalize_run simpler_finalize_run_with_delivery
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
        supported=0,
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
        shared_storage=False,
        comm_admission=False,
        pipeline_depth=None,
        framework=False,
        retryable_retention=False,
        comm_lifecycle=False,
        host_map=False,
        peer_cancel=False,
    ):
        nonlocal next_library_id
        key = (
            supported,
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
            init_error,
            progress,
            shared_storage,
            comm_admission,
            pipeline_depth,
            framework,
            retryable_retention,
            comm_lifecycle,
            host_map,
            peer_cancel,
        )
        # Fault scripts retain their consumed failure budget in the loaded DSO.
        if finalize_failures == 0 and not init_gate and key in cache:
            return cache[key]
        source = build_dir / f"runtime_{next_library_id}.cpp"
        next_library_id += 1
        sentinels = source.with_suffix(".sentinels.cpp")
        library = source.with_suffix(".so")
        size = (
            "0" if early_failure == "size" else ("sizeof(NativeRunDescriptor) + 48" if progress else "sizeof(uint64_t)")
        )
        alignment = "3 * alignof(uint64_t)" if early_failure == "alignment" else "alignof(uint64_t)"
        releasable = (
            "0" if early_failure == "grant_cleanup" else "(context->initialized == 0 || context->cleanup_proven)"
        )
        contract_depth = (2 if progress else 1) if pipeline_depth is None else pipeline_depth
        source.write_text(
            '#include "runtime_c_api.h"\n'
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
            "    static const PipelineContract contract{PTO_PIPELINE_CONTRACT_ABI_VERSION, 2, "
            f"{contract_depth}, {{\n"
            "        {PTO_PIPELINE_AICPU_STREAM, PTO_PIPELINE_EXEC_HANDLE, 0},\n"
            "        {PTO_PIPELINE_AICORE_STREAM, PTO_PIPELINE_EXEC_HANDLE, 0}}};\n"
            "    return &contract;\n"
            "}\n"
            "int simpler_init(DeviceContextHandle ctx, int, const uint8_t *, size_t, const uint8_t *, size_t,\n"
            "                 const uint8_t *, size_t, const CallConfig *, int, const void *, uint64_t) {\n"
            "    auto *context = static_cast<Context *>(ctx);\n"
            "    ++program_inits; enter_init();\n"
            "    context->initialized = 1;\n"
            "    context->scratch = std::make_shared<Scratch>();\n"
            f"    return {init_result};\n"
            "}\n"
            + (
                "int simpler_kernel_mode_supported(DeviceContextHandle ctx) {\n"
                "    if (ctx == nullptr || static_cast<Context *>(ctx)->initialized != 0) std::abort();\n"
                f"    return {supported};\n"
                "}\n"
                if "simpler_kernel_mode_supported" not in missing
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
                    "const uint8_t *, size_t, const uint8_t *, size_t, const CallConfig *cfg, uint64_t generation) {\n"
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
                    + (
                        "int simpler_launch_run_on_stream(DeviceContextHandle, RuntimeHandle, void *, RuntimeHandle) "
                        "{ std::abort(); }\n"
                        if not progress
                        else ""
                    )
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
                    "static int memory_calls = 0, allocated = 0, device_free_calls = 0;\n"
                    "static unsigned char backing[64][64];\n"
                    'extern "C" int test_memory_calls() { return memory_calls; }\n'
                    'extern "C" int test_device_free_calls() { return device_free_calls; }\n'
                    "void *device_malloc_ctx(DeviceContextHandle, size_t bytes) {\n"
                    "    ++memory_calls; if (bytes > 64 || allocated == 64) std::abort();\n"
                    "    return backing[allocated++];\n"
                    "}\n"
                    "void device_free_ctx(DeviceContextHandle, void *) { ++memory_calls; ++device_free_calls; }\n"
                    "int device_free_caller_buffer_ctx(DeviceContextHandle, void *) {\n"
                    "    ++memory_calls; ++device_free_calls; return 0;\n"
                    "}\n"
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
            "committed_device_memory_ctx",
            "simpler_prepare_run",
            "simpler_launch_run",
            "simpler_launch_run_joined",
            "simpler_validate_caller_stream",
            "simpler_launch_run_on_stream",
            "simpler_poll_run",
            "simpler_wait_run",
            "simpler_wait_run_completion",
            "simpler_collect_run_verdict",
            "simpler_progress_run_observation",
            "simpler_finalize_run",
            "simpler_finalize_run_with_delivery",
            "supports_concurrent_native_prepare_ctx",
            "supports_joined_native_launch_ctx",
            "get_run_stream_set_create_count",
            "get_aicpu_dlopen_count",
            "get_host_dlopen_count",
            "device_borrow_caller_buffers_ctx",
            "device_release_caller_buffers_ctx",
        }
        if retryable_retention:
            progress_symbols |= {
                "device_retain_caller_buffers_retryable_ctx",
                "device_settle_retained_caller_buffers_ctx",
            }
        if host_map:
            progress_symbols |= {
                "host_ddr_map_ctx",
                "host_ddr_unmap_ctx",
            }
        if peer_cancel:
            progress_symbols |= {
                "simpler_bind_peer_cancel",
            }
        if comm_lifecycle:
            progress_symbols |= {
                "simpler_query_run_completion",
            }
        if progress:
            with source.open("a", encoding="utf-8") as output:
                if not borrowed:
                    output.write("int simpler_validate_caller_stream(DeviceContextHandle, void *) { return 0; }\n")
                output.write(
                    textwrap.dedent(r"""
                    #include "native_run_storage_tag.h"
                    #include "native_submission.h"
                    #include <sys/mman.h>
                    #include <unistd.h>
                    #include <new>
                    #include <thread>
                    // Shared lock-free words survive the real Worker's fork on both
                    // supported host OSes, without a process-shared pthread extension.
                    constexpr int LATE_GET_VALUE = 46;
                    constexpr int URMA_DRAIN_PROBES = 47;
                    constexpr int VERDICT_GATE_ENABLED = 48;
                    constexpr int VERDICT_GATE_ENTERED = 49;
                    constexpr int VERDICT_GATE_RELEASE = 50;
                    constexpr int VERDICT_GATE_RC = 51;
                    constexpr int FINALIZE_ORDINAL2_GATE = 52;
                    constexpr int FINALIZE_ORDINAL2_ENTERED = 53;
                    constexpr int FINALIZE_ORDINAL2_RELEASE = 54;
                    constexpr int JOINED_LAUNCH_RC = 55;
                    constexpr int PROVE_LAST_USE_ON_ERROR_FINALIZE = 56;
                    constexpr int FINALIZE_ORDINAL1_GATE_ON_CALL = 57;
                    constexpr int FINALIZE_ORDINAL1_ENTERED = 58;
                    constexpr int FINALIZE_ORDINAL1_RELEASE = 59;
                    constexpr int RETRYABLE_RETAINS = 60;
                    constexpr int RETRYABLE_SETTLES_PROVEN = 61;
                    constexpr int ORDINAL1_FINALIZE_CALLS = 62;
                    constexpr int PROVEN_BORROW_RELEASES = 64;
                    constexpr int HOST_DDR_MAPS = 65;
                    constexpr int HOST_DDR_UNMAPS = 66;
                    constexpr int DOMAIN_ALLOC_CALLS = 67;
                    constexpr int DOMAIN_RELEASE_CALLS = 68;
                    constexpr int CCU_STOP_CALLS = 69;
                    constexpr int PEER_CANCEL_OBSERVED = 70;
                    constexpr int GENERIC_POLL_ONCE_ORDINAL1 = 71;
                    constexpr int WAIT_INCOMPLETE_ONCE_ORDINAL1 = 72;
                    constexpr int VERDICT_POLL_ERROR_ORDINAL1 = 73;
                    constexpr int VERDICT_PROBE_CALLS = 74;
                    constexpr int CCU_FINISH_RC = 75;
                    constexpr int CCU_RECLAIM_RC = 76;
                    constexpr int VERDICT_POLL_ERROR_ALLOW = 77;
                    constexpr int COMMITTED_DEVICE_MEMORY = 78;
                    constexpr int VERDICT_GATE_SETTLED = 79;
                    constexpr int VERDICT_GATE_RETURNS = 80;
                    constexpr int STREAM_SYNC_TIMEOUT_MS = 81;
                    constexpr int STREAM_SYNC_BUDGET_MS = 82;
                    constexpr int DIAGNOSTIC_RC = 83;
                    constexpr int DIAGNOSTIC_READS = 84;
                    constexpr int DIAGNOSTIC_RELEASE = 85;
                    constexpr int ORDINAL1_FINALIZE_RETURNS = 86;
                    constexpr int OBSERVED_DIAGNOSTIC_RC = 87;
                    constexpr int STREAM_SYNC_TIMEOUT_RC = 507046;
                    struct SharedProgress { int values[88]; };
                    static_assert(__atomic_always_lock_free(sizeof(int), nullptr));
                    static SharedProgress *progress;
                    static uint32_t *late_get_output;
                    extern "C" int test_progress_init() {
                        void *memory = mmap(nullptr, sizeof(SharedProgress), PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_ANONYMOUS, -1, 0);
                        if (memory == MAP_FAILED) return -1;
                        progress = new (memory) SharedProgress{};
                        late_get_output = nullptr;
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
                    size_t committed_device_memory_ctx(DeviceContextHandle) {
                        return test_progress_get(COMMITTED_DEVICE_MEMORY);
                    }
                    extern "C" void test_delay_get(int peer_value) {
                        test_progress_set(LATE_GET_VALUE, peer_value);
                        test_progress_set(32, SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING);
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
                    extern "C" int test_invoke_native_submission(void *api_ptr) {
                        auto *api = static_cast<SimplerNativeSubmission *>(api_ptr);
                        char msg[256]{};
                        return api->submit(api->context, msg, sizeof(msg));
                    }
                    struct ProgressRun {
                        uint64_t magic;
                        NativeRunDescriptor descriptor;
                        int ordinal;
                        int observed_rc = 0;
                        bool observation_started = false;
                        std::atomic<const int32_t *> peer_cancel_ptr{nullptr};
                        int32_t detached_cancel_word = 0;
                    };
                    static_assert(sizeof(ProgressRun) <= sizeof(NativeRunDescriptor) + 48);
                    int simpler_prepare_run(DeviceContextHandle, RuntimeHandle storage, int32_t,
                                            const void *, const CallConfig *, const NativeRunDescriptor *descriptor) {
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
                        if (run->descriptor.accepted_state)
                            __atomic_store_n(run->descriptor.accepted_state,
                                run->descriptor.accepted_value, __ATOMIC_RELEASE);
                        increment(1);
                        return 0;
                    }
                    int simpler_launch_run_on_stream(
                        DeviceContextHandle ctx, RuntimeHandle storage, void *, RuntimeHandle predecessor) {
                        if (predecessor != nullptr) {
                            if (const int joined_rc = test_progress_get(JOINED_LAUNCH_RC)) return joined_rc;
                        }
                        return simpler_launch_run(ctx, storage);
                    }
                    int simpler_launch_run_joined(DeviceContextHandle ctx, RuntimeHandle storage, RuntimeHandle) {
                        increment(40);
                        if (const int joined_rc = test_progress_get(JOINED_LAUNCH_RC)) return joined_rc;
                        return simpler_launch_run(ctx, storage);
                    }
                    int simpler_collect_run_verdict(DeviceContextHandle, RuntimeHandle storage, int timeout_ms) {
                        auto *run = static_cast<ProgressRun *>(storage);
                        const int verdict_call = increment(VERDICT_PROBE_CALLS);
                        if (run->ordinal == 1) {
                            const int poll_err_mode = test_progress_get(VERDICT_POLL_ERROR_ORDINAL1);
                            if (poll_err_mode != 0) {
                                if (poll_err_mode == 2) {
                                    if (!test_progress_wait(VERDICT_POLL_ERROR_ALLOW, verdict_call, 10000)) return -96;
                                }
                                return SIMPLER_NATIVE_RUN_POLL_ERROR;
                            }
                        }
                        if (run->ordinal == 1 &&
                            __atomic_exchange_n(
                                &progress->values[WAIT_INCOMPLETE_ONCE_ORDINAL1], 0, __ATOMIC_ACQ_REL)) {
                            return SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
                        }
                        if (run->ordinal == 1 && timeout_ms != 0 && test_progress_get(VERDICT_GATE_ENABLED)) {
                            int runtime_budget = test_progress_get(STREAM_SYNC_TIMEOUT_MS);
                            if (runtime_budget == 0) runtime_budget = 6000;
                            const bool caller_capped = timeout_ms > 0 && timeout_ms < runtime_budget;
                            test_progress_set(STREAM_SYNC_BUDGET_MS, caller_capped ? timeout_ms : runtime_budget);
                            test_progress_set(VERDICT_GATE_ENTERED, 1);
                            const int wait_budget = caller_capped ? timeout_ms : 10000;
                            const bool signaled = test_progress_wait(VERDICT_GATE_RELEASE, 1, wait_budget);
                            increment(VERDICT_GATE_RETURNS);
                            if (!signaled) {
                                return caller_capped ? SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE : -93;
                            }
                            // The expiry signal drives the simulated SDK clock after the
                            // mailbox response. A caller-capped expiry stays retryable.
                            if (test_progress_get(VERDICT_GATE_RELEASE) == 2) {
                                return caller_capped ? SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE : STREAM_SYNC_TIMEOUT_RC;
                            }
                            test_progress_set(VERDICT_GATE_SETTLED, 1);
                            if (const int rc = test_progress_get(VERDICT_GATE_RC)) return rc;
                            return SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING;
                        }
                        if (run->ordinal == 1) {
                            if (const int verdict = test_progress_get(39)) return verdict;
                        }
                        return (test_progress_get(3) || test_progress_get(8 + run->ordinal) > 0)
                            ? 0
                            : SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING;
                    }
                    int simpler_poll_run(DeviceContextHandle, RuntimeHandle storage) {
                        auto *run = static_cast<ProgressRun *>(storage);
                        if (const int32_t *cancel = run->peer_cancel_ptr.load(std::memory_order_acquire);
                            cancel != nullptr && __atomic_load_n(cancel, __ATOMIC_ACQUIRE) != 0) {
                            increment(PEER_CANCEL_OBSERVED);
                        }
                        if (run->ordinal == 1 &&
                            __atomic_exchange_n(&progress->values[GENERIC_POLL_ONCE_ORDINAL1], 0, __ATOMIC_ACQ_REL)) {
                            return SIMPLER_NATIVE_RUN_POLL_ERROR;
                        }
                        if (run->ordinal == 1 && test_progress_get(29) && test_progress_get(9)) {
                            test_progress_set(30, 1);
                            if (!test_progress_wait(31, 1, 10000)) return -92;
                        }
                        const int completion = test_progress_get(8 + run->ordinal);
                        if (completion < 0) return SIMPLER_NATIVE_RUN_POLL_ERROR;
                        const bool complete = test_progress_get(3) || completion;
                        if (complete) {
                            if (late_get_output) {
                                *late_get_output = static_cast<uint32_t>(test_progress_get(LATE_GET_VALUE));
                                late_get_output = nullptr;
                            }
                            increment(37);
                        }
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
                        const bool drain_pending = test_progress_get(32) == SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING;
                        const int completion = test_progress_get(8 + run->ordinal);
                        if (drain_pending && completion < 0) return completion;
                        const int rc = simpler_poll_run(ctx, storage);
                        if (rc == SIMPLER_NATIVE_RUN_POLL_COMPLETE) {
                            *complete = 1;
                            return 0;
                        }
                        if (rc != SIMPLER_NATIVE_RUN_POLL_NOT_READY) return rc;
                        if (run->ordinal == 1 && test_progress_get(39) == SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING) {
                            increment(URMA_DRAIN_PROBES);
                            return SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING;
                        }
                        if (drain_pending) {
                            increment(URMA_DRAIN_PROBES);
                            return 0;
                        }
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
                        run->observed_rc = result;
                        return result;
                    }
                    int simpler_finalize_run_with_delivery(
                        DeviceContextHandle, RuntimeHandle storage, int deliver_outputs) {
                        const auto *run = static_cast<const ProgressRun *>(storage);
                        auto sample_cancel = [&] {
                            if (const int32_t *cancel = run->peer_cancel_ptr.load(std::memory_order_acquire);
                                cancel != nullptr && __atomic_load_n(cancel, __ATOMIC_ACQUIRE) != 0) {
                                increment(PEER_CANCEL_OBSERVED);
                            }
                        };
                        sample_cancel();
                        if (run->ordinal == 1) {
                            const int call_no = increment(ORDINAL1_FINALIZE_CALLS);
                            const int gate_call = test_progress_get(FINALIZE_ORDINAL1_GATE_ON_CALL);
                            if (gate_call > 0 && call_no == gate_call) {
                                test_progress_set(FINALIZE_ORDINAL1_ENTERED, 1);
                                if (!test_progress_wait(FINALIZE_ORDINAL1_RELEASE, 1, 10000)) return -95;
                            }
                            if (const int detail = test_progress_get(DIAGNOSTIC_RC)) {
                                if (!test_progress_wait(3, 1, 10000)) return -95;
                                increment(DIAGNOSTIC_READS);
                                if (!test_progress_wait(DIAGNOSTIC_RELEASE, 1, 10000)) return -97;
                                test_progress_set(OBSERVED_DIAGNOSTIC_RC, detail);
                            }
                        }
                        if (run->ordinal == 2 && test_progress_get(FINALIZE_ORDINAL2_GATE)) {
                            test_progress_set(FINALIZE_ORDINAL2_ENTERED, 1);
                            if (!test_progress_wait(FINALIZE_ORDINAL2_RELEASE, 1, 10000)) return -94;
                        }
                        sample_cancel();
                        increment(4);
                        if (const int error = test_progress_get(33)) return error;
                        // Model call-owned Program result delivery at this C ABI leaf.
                        // These are CPU outputs, not a claim about device DMA.
                        if (deliver_outputs && run->observed_rc == 0)
                            test_progress_set(20 + run->ordinal, 1000 + run->ordinal);
                        if (test_progress_get(PROVE_LAST_USE_ON_ERROR_FINALIZE)) {
                            publish_proved_last_use(storage, run->descriptor.run_epoch);
                        } else {
                            *static_cast<uint64_t *>(storage) = 0;
                        }
                        increment(45);
                        if (run->ordinal == 1) increment(ORDINAL1_FINALIZE_RETURNS);
                        --live_progress_runs;
                        return 0;
                    }
                    int simpler_finalize_run(DeviceContextHandle ctx, RuntimeHandle storage) {
                        return simpler_finalize_run_with_delivery(ctx, storage, 1);
                    }
                    int device_borrow_caller_buffers_ctx(DeviceContextHandle, const CallerBufferSpan *spans,
                                                        uint32_t count, uint64_t) {
                        if (count && test_progress_get(32) == SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING) {
                            if (count != 1 || spans[0].bytes != sizeof(uint32_t)) std::abort();
                            late_get_output = reinterpret_cast<uint32_t *>(spans[0].addr);
                        }
                        if (count && !test_progress_get(32) && !test_progress_get(18) && !test_progress_get(3) &&
                            !test_progress_get(CCU_FINISH_RC) && !test_progress_get(VERDICT_GATE_RC))
                            std::abort();
                        test_progress_set(36, static_cast<int>(count));
                        return 0;
                    }
                    void device_release_caller_buffers_ctx(DeviceContextHandle, uint64_t, int keep) {
                        if (keep && !test_progress_get(32) && !test_progress_get(33)) std::abort();
                        test_progress_set(35, keep);
                        if (keep) increment(43);
                        else increment(PROVEN_BORROW_RELEASES);
                    }
                    int supports_concurrent_native_prepare_ctx(DeviceContextHandle) { return 1; }
                    int supports_joined_native_launch_ctx(DeviceContextHandle) { return 1; }
                    size_t get_aicpu_dlopen_count(DeviceContextHandle) { return 0; }
                    size_t get_host_dlopen_count(DeviceContextHandle) { return 0; }
                    """)
                    + f"size_t get_run_stream_set_create_count(DeviceContextHandle) {{ return {contract_depth}; }}\n"
                    + (
                        textwrap.dedent("""
                        int simpler_transfer_completed_kernel_run(DeviceContextHandle ctx, RuntimeHandle storage) {
                            return simpler_finalize_run_with_delivery(ctx, storage, 0);
                        }
                        int simpler_observe_framework_submissions(DeviceContextHandle, int *all_observed) {
                            if (all_observed != nullptr) *all_observed = 1;
                            return 0;
                        }
                        """)
                        if framework
                        else ""
                    )
                    + (
                        textwrap.dedent("""
                        void device_retain_caller_buffers_retryable_ctx(
                            DeviceContextHandle, uint64_t, uint64_t) {
                            increment(RETRYABLE_RETAINS);
                        }
                        void device_settle_retained_caller_buffers_ctx(
                            DeviceContextHandle, uint64_t, uint64_t, int proven_done) {
                            if (proven_done) increment(RETRYABLE_SETTLES_PROVEN);
                        }
                        """)
                        if retryable_retention
                        else ""
                    )
                    + (
                        textwrap.dedent("""
                        extern "C" int host_ddr_map_ctx(
                            DeviceContextHandle, int, uint64_t host, uint64_t, uint64_t *mapped, unsigned *registered) {
                            increment(HOST_DDR_MAPS);
                            *mapped = host;
                            *registered = 1;
                            return 0;
                        }
                        extern "C" int host_ddr_unmap_ctx(DeviceContextHandle, int, uint64_t) {
                            increment(HOST_DDR_UNMAPS);
                            return 0;
                        }
                        """)
                        if host_map
                        else ""
                    )
                    + (
                        textwrap.dedent("""
                        int simpler_bind_peer_cancel(
                            DeviceContextHandle, RuntimeHandle storage, const int32_t *request) {
                            if (storage == nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;
                            if (*static_cast<const uint64_t *>(storage) != UINT64_C(0x534d504c52554e31))
                                return PTO_RUNTIME_ERR_INVALID_STATE;
                            auto *run = static_cast<ProgressRun *>(storage);
                            if (request == nullptr) {
                                const int32_t *cur = run->peer_cancel_ptr.load(std::memory_order_acquire);
                                if (cur != nullptr && cur != &run->detached_cancel_word) {
                                    __atomic_store_n(&run->detached_cancel_word,
                                        __atomic_load_n(cur, __ATOMIC_ACQUIRE), __ATOMIC_RELEASE);
                                    run->peer_cancel_ptr.store(&run->detached_cancel_word, std::memory_order_release);
                                }
                                return 0;
                            }
                            run->peer_cancel_ptr.store(request, std::memory_order_release);
                            return 0;
                        }
                        """)
                        if peer_cancel
                        else ""
                    )
                    + (
                        textwrap.dedent("""
                        int simpler_query_run_completion(DeviceContextHandle, RuntimeHandle storage) {
                            auto *run = static_cast<ProgressRun *>(storage);
                            return (test_progress_get(3) || test_progress_get(8 + run->ordinal) > 0 ||
                                    (run->ordinal == 1 && test_progress_get(39) > 0))
                                ? SIMPLER_NATIVE_RUN_POLL_COMPLETE
                                : SIMPLER_NATIVE_RUN_POLL_NOT_READY;
                        }
                        """)
                        if comm_lifecycle
                        else ""
                    )
                )

        if shared_storage:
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
            "comm_destroy",
        }
        comm_lifecycle_symbols = comm_symbols | {
            "comm_abort_domain_windows",
            "comm_barrier",
            "comm_global_domain_prepare",
            "comm_global_domain_import",
            "comm_global_domain_release",
            "comm_global_domain_unmap",
            "comm_register_ccu_callable",
            "comm_register_domain_ccu",
            "comm_prepare_ccu_run_set",
            "comm_control_ccu_run_set",
            "comm_release_ccu_registration",
        }
        if comm_admission:
            with source.open("a", encoding="utf-8") as output:
                output.write(
                    textwrap.dedent("""
                    #include "../platform_comm/comm.h"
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
                    extern "C" int comm_destroy(CommHandle) { record("comm-destroyed"); return 0; }
                """)
                )
        elif comm_lifecycle:
            with source.open("a", encoding="utf-8") as output:
                output.write(
                    textwrap.dedent("""
                    #include "../platform_comm/comm.h"
                    extern "C" int ensure_acl_ready_ctx(void *, int) { return 0; }
                    extern "C" void *create_comm_stream_ctx(void *) { return reinterpret_cast<void *>(2); }
                    extern "C" int destroy_comm_stream_ctx(void *, void *) { return 0; }
                    extern "C" CommHandle comm_init(int rank, int, void *, const char *) {
                        return reinterpret_cast<CommHandle>(static_cast<uintptr_t>(rank + 1));
                    }
                    extern "C" int comm_alloc_domain_windows(
                        CommHandle, uint64_t allocation_id, const uint32_t *, size_t, uint32_t, size_t window_size,
                        uint32_t, uint64_t *ctx_out, uint64_t *base_out, size_t *size_out,
                        const CommWorkspaceConfig *) {
                        increment(DOMAIN_ALLOC_CALLS);
                        *ctx_out = 0x1000 + allocation_id;
                        *base_out = reinterpret_cast<uint64_t>(backing[allocated++ % 64]);
                        *size_out = window_size;
                        return 0;
                    }
                    extern "C" int comm_release_domain_windows(CommHandle, uint64_t, size_t, uint32_t) {
                        increment(DOMAIN_RELEASE_CALLS);
                        return 0;
                    }
                    extern "C" int comm_abort_domain_windows(CommHandle, uint64_t, size_t, uint32_t) { return 0; }
                    extern "C" int comm_barrier(CommHandle) { return 0; }
                    extern "C" int comm_destroy(CommHandle) { return 0; }
                    extern "C" int comm_global_domain_prepare(
                        uint64_t, uint32_t, uint32_t, size_t, uint32_t, CommGlobalDomainDescriptor *, uint64_t *) {
                        return -1;
                    }
                    extern "C" int comm_global_domain_import(
                        uint64_t, const CommGlobalDomainDescriptor *, size_t, uint64_t *) {
                        return -1;
                    }
                    extern "C" int comm_global_domain_release(uint64_t) { return 0; }
                    extern "C" int comm_global_domain_unmap(uint64_t) { return 0; }
                    extern "C" int comm_register_ccu_callable(
                        CommHandle, uint32_t, uint64_t, const uint32_t *, size_t, uint32_t, const void *, size_t,
                        const uint8_t *, const uint8_t *, uint64_t *reg_out) {
                        *reg_out = 1;
                        return 0;
                    }
                    extern "C" int comm_register_domain_ccu(
                        CommHandle, uint64_t, uint64_t, uint32_t, const void *, size_t, const uint8_t *,
                        const uint8_t *, uint64_t *reg_out) {
                        *reg_out = 1;
                        return 0;
                    }
                    extern "C" int comm_prepare_ccu_run_set(
                        CommHandle, const uint64_t *, size_t, uint64_t, uint64_t *id_out, uint64_t *ws_out) {
                        *id_out = 1;
                        *ws_out = 0x2000;
                        return 0;
                    }
                    extern "C" int comm_control_ccu_run_set(CommHandle, uint64_t, uint32_t op) {
                        if (op == 3) {
                            if (const int rc = test_progress_get(CCU_FINISH_RC)) return rc;
                        }
                        if (op == 4) increment(CCU_STOP_CALLS);
                        if (op == 7) {
                            if (const int rc = test_progress_get(CCU_RECLAIM_RC)) return rc;
                        }
                        return 0;
                    }
                    extern "C" int comm_release_ccu_registration(CommHandle, uint64_t) { return 0; }
                """)
                )

        # These symbols are only resolved during init; any invocation is a test failure.
        # A separate TU keeps the sentinels independent of the C ABI parameter lists.
        sentinels.write_text(
            "#include <cstdlib>\n#include <cstdio>\n"
            + "".join(
                f'extern "C" void {symbol}() {{ '
                f'std::fprintf(stderr, "unexpected runtime leaf: {symbol}\\n"); std::abort(); }}\n'
                for symbol in (*unused_symbols, *_KERNEL_LIFECYCLE_SYMBOLS)
                if symbol not in missing
                and not (comm_admission and symbol in comm_symbols)
                and not (comm_lifecycle and symbol in comm_lifecycle_symbols)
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


@pytest.fixture(params=[1, 2], ids=["serial-grant1", "staged-grant2"])
def semantic_terminal_owner(monkeypatch, kernel_symbol_runtime, request):
    """Real forked child and native lane; only the runtime transport is a CPU DSO."""
    import simpler.worker as worker_module  # noqa: PLC0415

    monkeypatch.setattr(logging.getLogger("simpler"), "level", logging.WARNING)
    control = _progress_control(monkeypatch, kernel_symbol_runtime)
    depth = request.param
    worker = Worker(
        level=3,
        device_ids=[0],
        num_sub_workers=0,
        platform="a2a3sim",
        runtime="tensormap_and_ringbuffer",
        pipeline_depth=depth,
        launch_depth=depth,
    )
    target = ChipCallable.build(signature=[], func_name="semantic_terminal_bridge", binary=b"\0", children=[])
    handle = worker.register(target)
    worker.init()

    def entry_state(run_id):
        mapping = worker._chip_shms[0].buf
        assert mapping is not None
        offset = worker_module.MAILBOX_RUN_ENTRY_TABLE_OFFSET
        stride = worker_module.MAILBOX_RUN_ENTRY_STRIDE
        for start in range(offset, len(mapping), stride):
            entry = mapping[start : start + stride]
            try:
                if worker_module._read_run_entry_identity(entry)[1] == run_id:
                    address = worker_module._buffer_field_addr(entry, 0)
                    generation = worker_module._mailbox_load_u64(address + worker_module._OFF_ENTRY_GENERATION)
                    assert generation % 2 == 1, "the parent already reclaimed a supposedly pending entry"
                    return worker_module._mailbox_load_i32(address + worker_module._OFF_ENTRY_STATE)
            finally:
                entry.release()
        pytest.fail("this real child has no entry for the accepted run")

    try:
        assert worker._chip_run_resource_set_counts == [depth]
        yield worker, control, handle, entry_state
    finally:
        control.test_progress_set(16, 1)
        control.test_progress_set(3, 1)
        worker.close()


_URMA_DRAIN_PROBES = 47


@pytest.fixture
def l3_progress_owner(monkeypatch, kernel_symbol_runtime, request):
    """Real local parent/child with only the runtime transport replaced by CPU leaves."""
    monkeypatch.setattr(logging.getLogger("simpler"), "level", logging.WARNING)
    case = getattr(request, "param", 2)
    has_operand = case in ("operand", "operand-and-output")
    pipeline_depth, launch_depth = case if isinstance(case, tuple) else (2, 1 if has_operand else case)
    control = _progress_control(
        monkeypatch, kernel_symbol_runtime, pipeline_depth=pipeline_depth if pipeline_depth > 2 else None
    )
    worker = Worker(
        level=3,
        device_ids=[0],
        num_sub_workers=0,
        platform="a2a3sim",
        runtime="tensormap_and_ringbuffer",
        pipeline_depth=pipeline_depth,
        launch_depth=launch_depth,
    )
    signature = [ArgDirection.IN] if has_operand else []
    if case == "operand-and-output":
        signature.append(ArgDirection.OUT)
    target = ChipCallable.build(signature=signature, func_name="physical_delivery", binary=b"\0", children=[])
    handle = worker.register(target)
    worker.init()
    try:
        yield worker, control, handle
    finally:
        control.test_progress_set(3, 1)
        worker.close()


def _use_runtime_binaries(monkeypatch, binaries):
    """Install a fake builder without initializing a CANN runtime compiler."""
    from simpler_setup import runtime_builder  # noqa: PLC0415

    builder = SimpleNamespace(get_binaries=lambda *args, **kwargs: binaries)
    monkeypatch.setattr(runtime_builder, "RuntimeBuilder", lambda *args, **kwargs: builder)


def _bind_progress_control(runtime):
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
    return control


def _progress_control(monkeypatch, kernel_symbol_runtime, **options):
    runtime = kernel_symbol_runtime(borrowed=True, memory=True, progress=True, **options)
    control = _bind_progress_control(runtime)
    _use_runtime_binaries(
        monkeypatch, SimpleNamespace(host_path=runtime, aicpu_path=os.devnull, aicore_path=os.devnull)
    )
    return control


def _l2_get_worker(monkeypatch, kernel_symbol_runtime):
    control = _progress_control(monkeypatch, kernel_symbol_runtime)
    worker = Worker(level=2, device_id=0, platform="a2a3sim", runtime="tensormap_and_ringbuffer")
    target = worker.register(
        ChipCallable.build(signature=[ArgDirection.OUT], func_name="get", binary=b"\0", children=[])
    )
    worker.init()
    return worker, control, target


def _progress_output(worker, words):
    buffer = Buffer.wrap(address=ctypes.addressof(words) + 4, nbytes=4, location=worker.device_location)
    args = TaskArgs()
    args.add_tensor(Tensor(buffer, shapes=(1,), dtype=DataType.INT32), TensorArgType.OUTPUT)
    return buffer, args


class _MailboxProbe:
    """Shared-memory mailbox observer for L3 progress and frame-ack tests."""

    def __init__(self, worker, *, pipeline_depth: int = 2, chip_index: int = 0):
        from simpler import worker as worker_module  # noqa: PLC0415
        from simpler.task_interface import (  # noqa: PLC0415
            MAILBOX_FRAME_SIZE,
            MAILBOX_REQUEST_FRAMES,
            MAILBOX_RUN_ENTRY_STRIDE,
            MAILBOX_RUN_ENTRY_TABLE_OFFSET,
            mailbox_run_entry_count,
        )

        shared = worker._chip_shms[chip_index].buf  # noqa: SLF001 -- inspect shared mailbox directly
        assert shared is not None
        self._wm = worker_module
        self._base = ctypes.addressof(ctypes.c_char.from_buffer(shared))
        self._entry_count = mailbox_run_entry_count(pipeline_depth)
        self._table_off = MAILBOX_RUN_ENTRY_TABLE_OFFSET
        self._stride = MAILBOX_RUN_ENTRY_STRIDE
        self._frame_size = MAILBOX_FRAME_SIZE
        self._frame_count = MAILBOX_REQUEST_FRAMES

    def _entry_addr(self, index: int, field_offset: int) -> int:
        return self._base + self._table_off + index * self._stride + field_offset

    def entry_generations(self) -> list[int]:
        return [
            self._wm._mailbox_load_u64(self._entry_addr(i, self._wm._OFF_ENTRY_GENERATION))
            for i in range(self._entry_count)
        ]

    def consumed_generations(self) -> list[int]:
        return [
            self._wm._mailbox_load_u64(self._entry_addr(i, self._wm._OFF_ENTRY_FRAME_CONSUMED_GENERATION))
            for i in range(self._entry_count)
        ]

    def frame_state_addrs(self) -> list[int]:
        return [self._base + (1 + i) * self._frame_size + self._wm._OFF_STATE for i in range(self._frame_count)]

    def frame_states(self) -> list[int]:
        return [self._wm._mailbox_load_i32(addr) for addr in self.frame_state_addrs()]

    def request_word_addrs(self) -> list[int]:
        return [self._entry_addr(i, self._wm._OFF_ENTRY_OBSERVATION_REQUESTED) for i in range(self._entry_count)]

    def entry_cancel_addr(self, index: int = 0) -> int:
        return self._entry_addr(index, self._wm._OFF_ENTRY_PEER_CANCEL_REQUESTED)

    def all_frames_idle(self, states: list[int] | None = None) -> bool:
        current = self.frame_states() if states is None else states
        return all(state == self._wm._IDLE for state in current)

    def wait_for_word(self, addresses: list[int], expected: int, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while not any(self._wm._mailbox_load_i32(addr) == expected for addr in addresses):
            assert time.monotonic() < deadline
            threading.Event().wait(0.001)

    def wait_until(self, predicate, *, timeout: float = 5.0, sleep_s: float = 0.001, fail_msg) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            if sleep_s > 0:
                threading.Event().wait(sleep_s)
        pytest.fail(fail_msg())


def _delivery_waiter(run, results, *, daemon=None):
    def observe():
        try:
            run.wait(timeout=10)
            results.append("delivered")
        except BaseException as error:  # noqa: BLE001 -- surface thread failures to the test
            results.append(error)

    return threading.Thread(target=observe, daemon=daemon)


def _committed_memory_query(worker, replies):
    def query():
        try:
            # The endpoint waits for CONTROL_DONE before returning this read-only result.
            replies.append(worker._orch._o.committed_device_memory(0))
        except BaseException as error:  # noqa: BLE001 -- surfaced in the test thread
            replies.append(error)

    return threading.Thread(target=query, daemon=True)


def _submit_progress_call(worker, handle):
    return worker.submit(lambda orch, args, cfg: orch.submit_next_level(handle, TaskArgs(), worker=0))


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

    def test_unsupported_runtime_still_exports_lifecycle_symbols(self, kernel_symbol_runtime):
        # A runtime that cannot run kernel mode reports so through supported()
        # and still exports the whole family, the same way the comm group ships
        # not-supported stubs rather than omitting symbols.
        runtime = kernel_symbol_runtime(supported=0)
        worker = _ChipWorker()
        try:
            worker.init(str(runtime), os.devnull, os.devnull, "", device_id=0)
            assert worker.initialized
            assert worker.device_id == 0
        finally:
            worker.finalize()
        assert not worker.initialized
        assert worker.runtime_slot_count == 0

    def test_supported_runtime_with_complete_lifecycle_symbols(self, kernel_symbol_runtime):
        runtime = kernel_symbol_runtime(supported=1)
        worker = _ChipWorker()
        try:
            worker.init(str(runtime), os.devnull, os.devnull, "", device_id=0)
            assert worker.initialized
        finally:
            worker.finalize()

    @pytest.mark.parametrize(
        "missing",
        (
            *_KERNEL_LIFECYCLE_SYMBOLS,
            "simpler_kernel_mode_supported",
            "simpler_execution_environment_releasable_ctx",
            "simpler_get_init_error_ctx",
            "simpler_run",
            "simpler_prepare_run",
            "simpler_finalize_run_with_delivery",
        ),
    )
    def test_missing_required_runtime_symbol_allows_retry(self, kernel_symbol_runtime, missing):
        # Resolve the complete module contract before creating a context or
        # invoking either initialization path.
        incomplete = kernel_symbol_runtime(supported=1, missing=(missing,))
        complete = kernel_symbol_runtime(supported=0)
        observer = ctypes.CDLL(str(incomplete))
        before = observer.test_creates(), observer.test_program_inits(), observer.test_borrowed_inits()
        assert before == (0, 0, 0)
        worker = _ChipWorker()
        try:
            with pytest.raises(RuntimeError, match=f"dlsym failed for '{missing}'"):
                worker.init(str(incomplete), os.devnull, os.devnull, "", device_id=0)
            assert not worker.initialized
            assert worker.device_id == -1
            assert worker.runtime_slot_count == 0
            assert (observer.test_creates(), observer.test_program_inits(), observer.test_borrowed_inits()) == before
            worker.init(str(complete), os.devnull, os.devnull, "", device_id=0)
            assert worker.initialized
        finally:
            worker.finalize()

    def test_program_init_failure_after_kernel_symbol_resolution_allows_retry(self, kernel_symbol_runtime):
        failing = kernel_symbol_runtime(supported=1, init_result=-1000)
        complete = kernel_symbol_runtime(supported=0)
        worker = _ChipWorker()
        try:
            with pytest.raises(RuntimeError, match="simpler_init failed with code -1000"):
                worker.init(str(failing), os.devnull, os.devnull, "", device_id=0)
            assert not worker.initialized
            assert worker.runtime_slot_count == 0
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
        first = _submit_progress_call(worker, handle)
        second = None
        observer = threading.Thread(target=first.wait, kwargs={"timeout": 10})
        try:
            assert control.test_progress_wait(30, 1, 3000)
            control.test_progress_set(9, 0)
            observer.start()
            wait_for_word(request_words, 1)
            second = _submit_progress_call(worker, handle)
            wait_for_word(frame_states, worker_module._PREPARE_READY)
            control.test_progress_set(31, 1)

            assert control.test_progress_wait(0, 2, 2000), "B must prepare while A's result is still pending"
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

    @pytest.mark.parametrize("urma_drain", [False, True], ids=["running", "urma-drain-pending"])
    def test_l3_late_successor_stages_while_predecessor_observation_is_pending(self, l3_progress_owner, urma_drain):
        worker, control, handle = l3_progress_owner
        if urma_drain:
            control.test_delay_get(0)
        first = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 1, 5000)
        results = []

        waiter = _delivery_waiter(first, results)
        waiter.start()
        second = None
        try:
            deadline = time.monotonic() + 3.0
            while not (control.test_progress_get(38) or control.test_progress_get(6)):
                assert time.monotonic() < deadline, "A never entered native observation"
                threading.Event().wait(0.001)
            if urma_drain:
                assert control.test_progress_wait(_URMA_DRAIN_PROBES, 1, 1000)
            # This frame does not exist until AFTER the request has entered
            # native observation. The old pre-wait mailbox rescan cannot see it.
            second = _submit_progress_call(worker, handle)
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
        first = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 1, 5000)
        second = _submit_progress_call(worker, handle)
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
                if identity[4] == dispatch_id:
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
    def test_staged_observation_snapshot_never_reads_a_terminal_published_entry(self, mapped, recovery_required):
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
        discard = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "discard_unlaunched_ccu"
        )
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
            identity=(1,),
            entry_addr=100,
            entry_buf=b"a",
            activated=True,
            native_activated=True,
            chip_run=a_run,
            ended_published=True,
            observation_requested=False,
        )
        b = SimpleNamespace(
            index=1,
            identity=(2,),
            entry_addr=200,
            entry_buf=b"b",
            activated=False,
            native_activated=False,
            ccu_binding=None,
            chip_run=b_run,
            ended_published=False,
            observation_requested=False,
        )
        # The production sort uses dispatch_id at identity index4.
        a.identity = (0, 0, 0, 0, 1)
        b.identity = (0, 0, 0, 0, 2)
        staged_runs = {0: a, 1: b}
        host_uses = {b.identity} if mapped else set()

        def load(address):
            if terminal_b and address >= b.entry_addr:
                raise AssertionError("read B after its final terminal publication")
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
            body=[
                ast.parse('shutdown_message = ""').body[0],
                ast.parse("pending_invalid_header = None").body[0],
                discard,
                activation,
                observation,
            ],
            decorator_list=[],
        )

        def release_host_use(identity):
            assert identity == b.identity
            host_uses.remove(identity)
            events.append("release-host-b")

        context = {
            "_StagedRun": SimpleNamespace,
            "import_registry": SimpleNamespace(
                host_mappings=SimpleNamespace(release=release_host_use) if mapped else None
            ),
            "_format_exc": worker_module._format_exc,
            "staged_runs": staged_runs,
            "device_id": 0,
            "live_execution": False,
            "pending_activation": True,
            "pressure": False,
            "frame_addrs": [],
            "_mailbox_load_i32": load,
            "_read_run_entry_identity": lambda buf: a.identity if buf == b"a" else (),
            "fail_run": fail,
            "publish_completed_run": publish,
            "service_live_frames": contextlib.nullcontext,
            "pending_invalid_header": None,
            **{
                name: getattr(worker_module, name)
                for name in ("_ACTIVATE", "_OFF_ENTRY_STATE", "_OFF_ENTRY_OBSERVATION_REQUESTED")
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
        first = _submit_progress_call(worker, handle)
        second = _submit_progress_call(worker, handle)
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
            assert control.test_progress_get(21) == control.test_progress_get(22) == 0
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
                "outputs": [control.test_progress_get(21), control.test_progress_get(22)],
                "public_outcomes": outcomes,
            }
            print(f"OBSERVATION_RACE_FACTS {facts}", flush=True)
            assert outcomes["first"] is not None and "507018" in outcomes["first"]
            assert facts["observer_order"] == [1, 2]
            assert facts["native_results"] == [507018, 0]
            assert facts["finalizes"] == 2
            assert facts["outputs"] == [0, 0]
            assert outcomes["second"] is not None, (
                "the failed child freshly published success for its still-unobserved successor during teardown; "
                f"facts={facts}"
            )
            assert "507018" in outcomes["second"]
            original_identity = re.search(
                r"\(run_id=1 slot=0 generation=1 dispatch_id=1 run_epoch=[1-9]\d*\)", outcomes["first"]
            )
            assert original_identity is not None
            assert original_identity.group() in outcomes["second"]
        finally:
            control.test_progress_set(3, 1)

    @pytest.mark.parametrize("l3_progress_owner", [(1, 1), (2, 2)], indirect=True)
    def test_l3_explicit_wait_polls_a_launched_call_before_physical_end(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        run = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 1, 5000)
        result = []

        waiter = _delivery_waiter(run, result)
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
        run = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 1, 5000)
        result = []

        waiter = _delivery_waiter(run, result)
        waiter.start()
        try:
            assert control.test_progress_wait(38, 1, 5000)
            control.test_progress_set(39, 507047)
            # No physical completion was published. Expiry must still reach
            # the native error/cleanup path, with no output delivery.
            assert control.test_progress_wait(2, 1, 5000)
            assert control.test_progress_get(37) == control.test_progress_get(6) == 0
            # Confirmed observation error reaches the parent before teardown
            # finishes while native finalization stays blocked on last-use proof.
            waiter.join(5)
            assert not waiter.is_alive()
            assert run.done
            assert control.test_progress_get(4) == 0
            assert control.test_progress_get(38) == 1
        finally:
            control.test_progress_set(3, 1)
            waiter.join(10)
        assert not waiter.is_alive()
        assert len(result) == 1 and isinstance(result[0], RuntimeError)
        assert "progress_run_observation failed with code 507047" in str(result[0])
        assert control.test_progress_wait(4, 1, 5000)
        assert control.test_progress_get(4) == 1
        assert control.test_progress_get(21) == 0

    @pytest.mark.parametrize("cleanup_refusal", [False, True], ids=["wait-incomplete", "finalize-refused"])
    def test_l3_observation_failure_retains_unfinished_joined_runs_until_owner_close(
        self, l3_progress_owner, cleanup_refusal
    ):
        worker, control, handle = l3_progress_owner
        first = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 1, 5000)
        results = []

        waiter = _delivery_waiter(first, results)
        waiter.start()
        second = None
        try:
            assert control.test_progress_wait(38, 1, 5000)
            second = _submit_progress_call(worker, handle)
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
            if cleanup_refusal:
                assert control.test_progress_get(4) >= 2
                assert control.test_progress_get(42) == 0
            else:
                assert control.test_progress_get(42) >= 2
                assert control.test_progress_get(4) == 0
            assert control.test_progress_get(43) >= 2, "unproved native borrows must be retained"
            assert control.test_progress_get(37) == 0
            # Once A fails, the existing owner teardown may attempt B's bounded
            # physical wait. It still cannot prove completion in this scenario.
            assert control.test_progress_get(6) == 1
            assert control.test_progress_get(45) == 0, "unproved carriers must not be destroyed"
            assert control.test_progress_get(21) == control.test_progress_get(22) == 0
            worker.close()
            assert control.test_progress_get(44) == 1, "only the owner close discharges unresolved debt"
            assert control.test_progress_get(37) == control.test_progress_get(45) == 0
        finally:
            control.test_progress_set(3, 1)
            waiter.join(10)
            assert not waiter.is_alive()

    @pytest.mark.parametrize("l3_progress_owner", ["operand"], indirect=True)
    def test_l3_ordinary_native_wait_timeout_reaches_parent(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        operand = worker.device_memory(worker_id=0).malloc(4)
        args = TaskArgs()
        args.add_tensor(operand.tensor((1,), DataType.INT32), TensorArgType.INPUT)
        control.test_progress_set(32, -1008)  # Any cleanup wait still lacks a last-use proof.
        run = worker.submit(lambda orch, _args, cfg: orch.submit_next_level(handle, args, cfg, worker=0))
        assert control.test_progress_wait(1, 1, 5000)
        assert control.test_progress_get(5) != os.getpid()
        assert control.test_progress_get(36) == 1

        ended = threading.Event()
        result = []

        def wait():
            try:
                run.wait()
            except BaseException as error:
                result.append(error)
            finally:
                ended.set()

        waiter = threading.Thread(target=wait, daemon=True)
        waiter.start()
        try:
            assert control.test_progress_wait(38, 1, 5000)
            control.test_progress_set(41, 1)  # Strong cleanup cannot prove completion either.
            control.test_progress_set(16, 1)
            control.test_progress_set(39, -1008)
            assert ended.wait(3), "parent wait did not return after the native chip timeout"
            assert len(result) == 1 and isinstance(result[0], RuntimeError), result
            assert "progress_run_observation failed with code -1008" in str(result[0])
            assert control.test_progress_get(6) == 0
            assert control.test_progress_get(37) == 0, "no physical completion receipt"
            assert control.test_progress_get(45) == 0, "native carrier still holds the live execution"
            assert control.test_progress_wait(43, 1, 5000), "native borrows must be retained without proof of last use"
            assert control.test_progress_get(35) == 1, "device operand must be retained"
        finally:
            control.test_progress_set(3, 1)
            waiter.join(5)
        assert not waiter.is_alive()

    @pytest.mark.parametrize("bad_cqe", [False, True], ids=["late-cqe", "error-cqe"])
    def test_l3_observation_retries_pending_urma_on_lane_front(self, l3_progress_owner, bad_cqe):
        worker, control, handle = l3_progress_owner
        control.test_delay_get(0)
        first = _submit_progress_call(worker, handle)
        second = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 2, 5000)

        # Waiting on B drives the native FIFO's front, A. The parent's request
        # for each handle remains published after its own short timeout.
        with pytest.raises(TimeoutError):
            second.wait(timeout=0.1)
        assert control.test_progress_wait(_URMA_DRAIN_PROBES, 1, 5000)
        assert control.test_progress_get(38) == 1
        with pytest.raises(TimeoutError):
            first.wait(timeout=0.1)

        pending_probes = control.test_progress_get(_URMA_DRAIN_PROBES)
        assert control.test_progress_wait(_URMA_DRAIN_PROBES, pending_probes + 5, 5000)
        assert control.test_progress_get(2) == control.test_progress_get(6) == control.test_progress_get(37) == 0
        assert not first.done and not second.done
        assert control.test_progress_get(4) == 0

        control.test_progress_set(16, 1)  # Allow semantic observation of A.
        control.test_progress_set(9, 1)  # Deliver A's delayed completion.
        assert control.test_progress_wait(38, 2, 5000), "B must start its own cooperative observation once A retires"
        first.wait(timeout=5)
        assert control.test_progress_get(21) == 1001
        if bad_cqe:
            control.test_progress_set(18, -735)  # Native execution status observed for the error CQE.
            control.test_progress_set(10, -735)
            with pytest.raises(RuntimeError, match="-735"):
                second.wait(timeout=5)
            assert control.test_progress_get(22) == 0
        else:
            control.test_progress_set(10, 1)
            second.wait(timeout=5)
            assert control.test_progress_get(22) == 1002
            assert control.test_progress_get(6) == 0
            assert control.test_progress_get(4) == 2

    def test_l3_urma_drain_pending_does_not_block_other_run_requests(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        control.test_delay_get(0)
        control.test_progress_set(39, -1010)
        first = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 1, 5000)

        with pytest.raises(TimeoutError):
            first.wait(timeout=0.1)
        assert control.test_progress_wait(_URMA_DRAIN_PROBES, 3, 5000)
        assert control.test_progress_get(2) == 0
        assert not first.done

        second = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 2, 2000)

        control.test_progress_set(39, 0)
        control.test_progress_set(16, 1)
        control.test_progress_set(9, 1)
        control.test_progress_set(10, 1)
        first.wait(timeout=5)
        second.wait(timeout=5)
        assert control.test_progress_get(21) == 1001
        assert control.test_progress_get(22) == 1002
        assert control.test_progress_get(4) == 2

    @pytest.mark.parametrize("before_wait", [False, True], ids=["requested-observation", "ordinary-poll"])
    def test_l3_observation_failure_acks_mailbox_frames_while_drain_blocks(self, l3_progress_owner, before_wait):
        worker, control, handle = l3_progress_owner
        control.test_progress_set(18, 507018)
        control.test_progress_set(32, 507018)
        probe = _MailboxProbe(worker, pipeline_depth=2)

        first = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 1, 5000)

        results = []

        waiter = None
        second = None
        try:
            if before_wait:
                control.test_progress_set(9, -1)
            else:
                waiter = _delivery_waiter(first, results, daemon=True)
                waiter.start()
                assert control.test_progress_wait(38, 1, 5000)
                control.test_progress_set(39, 507018)
            assert control.test_progress_wait(2, 1, 5000)
            if before_wait:
                assert control.test_progress_get(38) == 0
                assert not first.done
                assert control.test_progress_get(4) == 0, "finalizer must still be held in simpler_wait_run"

                gens_before = probe.entry_generations()
                assert gens_before[0] >= 1 and gens_before[0] % 2 == 1
                assert max(gens_before[1:]) == 0

                second = _submit_progress_call(worker, handle)
                probe.wait_until(
                    lambda: any(gen >= 5 and gen % 2 == 0 for gen in probe.entry_generations()[1:])
                    and probe.all_frames_idle(),
                    fail_msg=lambda: (
                        f"second mailbox request was not acknowledged while drain blocked: "
                        f"gens={probe.entry_generations()}, frame_states={probe.frame_states()}"
                    ),
                )

                assert probe.entry_generations()[0] == gens_before[0]
                assert control.test_progress_get(4) == 0
                assert control.test_progress_get(0) == 1
                assert not first.done
            else:
                # A confirmed non-generic observation error reaches the parent before drain finishes.
                assert waiter is not None
                waiter.join(5.0)
                assert not waiter.is_alive()
                assert len(results) == 1 and isinstance(results[0], RuntimeError) and "507018" in str(results[0])
                assert control.test_progress_get(4) == 0, "finalizer must still be held in simpler_wait_run"
                assert control.test_progress_get(45) == 0, "native carrier must stay live while drain blocks"

                second = _submit_progress_call(worker, handle)
                probe.wait_until(
                    lambda: any(gen >= 5 and gen % 2 == 0 for gen in probe.entry_generations())
                    and probe.all_frames_idle(),
                    fail_msg=lambda: (
                        f"second mailbox request was not acknowledged while drain blocked: "
                        f"gens={probe.entry_generations()}, frame_states={probe.frame_states()}"
                    ),
                )
                assert control.test_progress_get(4) == 0
                assert control.test_progress_get(45) == 0

            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)
            if not before_wait:
                assert control.test_progress_wait(45, 1, 5000)
            if before_wait:
                with pytest.raises(RuntimeError, match="507018") as first_err:
                    first.wait(timeout=5.0)
                assert "-1000" not in str(first_err.value)
            with pytest.raises(RuntimeError, match=r"507018|-1000" if before_wait else "507018"):
                second.wait(timeout=5.0)
            assert control.test_progress_get(4) == 1
        finally:
            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)
            if waiter is not None:
                waiter.join(5.0)
                assert not waiter.is_alive()

    @pytest.mark.parametrize(
        ("prove_last_use", "after_end"),
        [(False, False), (True, False), (True, True)],
        ids=["unproven-finalize", "proven-finalize", "after-ended-proven"],
    )
    @pytest.mark.parametrize("l3_progress_owner", ["operand"], indirect=True)
    def test_l3_confirmed_error_reaches_parent_before_blocked_finalize_and_releases_once(
        self, l3_progress_owner, prove_last_use, after_end
    ):
        worker, control, handle = l3_progress_owner
        operand = worker.device_memory(worker_id=0).malloc(4)
        args = TaskArgs()
        args.add_tensor(operand.tensor((1,), DataType.INT32), TensorArgType.INPUT)

        if prove_last_use:
            control.test_progress_set(56, 1)  # PROVE_LAST_USE_ON_ERROR_FINALIZE = 1
        control.test_progress_set(57, 1)  # FINALIZE_ORDINAL1_GATE_ON_CALL = 1
        control.test_progress_set(18, 507018)
        control.test_progress_set(32, 507018)
        control.test_progress_set(16, 1)

        first = worker.submit(lambda orch, _args, cfg: orch.submit_next_level(handle, args, cfg, worker=0))
        assert control.test_progress_wait(1, 1, 5000)
        assert control.test_progress_get(36) == 1

        results: list[str | BaseException | None] = []

        waiter = _delivery_waiter(first, results, daemon=True)
        try:
            if after_end:
                control.test_progress_set(9, 1)  # physical END -> stream error observed in _observe_ended_error
                waiter.start()
            else:
                waiter.start()
                assert control.test_progress_wait(38, 1, 5000)
                control.test_progress_set(39, 507018)

            assert control.test_progress_wait(58, 1, 5000)  # FINALIZE_ORDINAL1_ENTERED
            waiter.join(5.0)
            assert not waiter.is_alive()
            assert len(results) == 1 and isinstance(results[0], RuntimeError) and "507018" in str(results[0])
            assert control.test_progress_get(59) == 0
            assert control.test_progress_get(4) == 0
            assert control.test_progress_get(45) == 0
            assert control.test_progress_get(43) == 0
            assert control.test_progress_get(64) == (1 if after_end else 0)

            control.test_progress_set(59, 1)
            assert control.test_progress_wait(45, 1, 5000)
            assert control.test_progress_get(62) == 1
            assert control.test_progress_get(4) == 1
            assert control.test_progress_get(45) == 1
            if prove_last_use:
                assert control.test_progress_wait(64, 1, 5000)
                assert control.test_progress_get(64) == 1
                assert control.test_progress_get(43) == 0
                assert control.test_progress_get(35) == 0
            else:
                assert control.test_progress_wait(43, 1, 5000)
                assert control.test_progress_get(43) == 1
                assert control.test_progress_get(64) == 0
                assert control.test_progress_get(35) == 1
        finally:
            control.test_progress_set(59, 1)
            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)
            waiter.join(5.0)
            assert not waiter.is_alive()

    def test_l3_confirmed_error_defers_two_rank_domain_and_host_map_until_finalize_settles(
        self, monkeypatch, kernel_symbol_runtime
    ):
        from simpler.task_interface import CommDomainHandle, TensorTransfer  # noqa: PLC0415

        monkeypatch.setattr(logging.getLogger("simpler"), "level", logging.WARNING)
        control = _progress_control(monkeypatch, kernel_symbol_runtime, comm_lifecycle=True, host_map=True)

        worker = Worker(
            level=3,
            device_ids=[0, 1],
            num_sub_workers=0,
            platform="a5",
            runtime="tensormap_and_ringbuffer",
            pipeline_depth=2,
            launch_depth=2,
        )
        target = ChipCallable.build(
            signature=[ArgDirection.IN, ArgDirection.IN], func_name="domain_map_fail", binary=b"\0", children=[]
        )
        handle = worker.register(target)
        worker.init()
        host_buf = worker.create_buffer(64)
        operand = worker.device_memory(worker_id=0).malloc(4)
        saved_domains: list[CommDomainHandle] = []
        closed_worker = False
        try:
            control.test_progress_set(56, 1)  # PROVE_LAST_USE_ON_ERROR_FINALIZE
            control.test_progress_set(57, 1)  # FINALIZE_ORDINAL1_GATE_ON_CALL
            control.test_progress_set(18, 507018)
            control.test_progress_set(32, 507018)
            control.test_progress_set(16, 1)

            def build_graph(orch, _args, cfg):
                dom = orch.allocate_domain(
                    name="run_dom",
                    members=[0, 1],
                    window_size=64,
                    retain_after_run=False,
                )
                saved_domains.append(dom)
                t_args = TaskArgs()
                t_args.add_tensor(operand.tensor((1,), DataType.INT32), TensorArgType.INPUT)
                t_args.add_tensor(
                    host_buf.tensor((4,), DataType.INT32),
                    TensorArgType.INPUT,
                    transfer=TensorTransfer.MAP,
                )
                orch.submit_next_level(handle, t_args, cfg, worker=0)

            first = worker.submit(build_graph)
            assert control.test_progress_wait(1, 1, 5000)
            assert control.test_progress_get(67) == 2  # DOMAIN_ALLOC_CALLS on both ranks
            assert control.test_progress_get(65) == 1  # HOST_DDR_MAPS on rank 0

            results: list[str | BaseException | None] = []

            waiter = _delivery_waiter(first, results, daemon=True)
            waiter.start()
            assert control.test_progress_wait(38, 1, 5000)
            control.test_progress_set(39, 507018)

            assert control.test_progress_wait(58, 1, 5000)  # FINALIZE_ORDINAL1_ENTERED
            waiter.join(5.0)
            assert not waiter.is_alive()
            assert len(results) == 1 and isinstance(results[0], RuntimeError) and "507018" in str(results[0])
            assert control.test_progress_get(59) == 0
            assert control.test_progress_get(68) == 0  # DOMAIN_RELEASE_CALLS == 0 while latched
            assert control.test_progress_get(66) == 0  # HOST_DDR_UNMAPS == 0 while latched
            assert control.test_progress_get(64) == 0  # PROVEN_BORROW_RELEASES == 0 while latched
            assert worker._cleanup_journal.has_kind("domain-retirement")

            control.test_progress_set(59, 1)
            assert control.test_progress_wait(64, 1, 5000)
            with pytest.raises(RuntimeError, match="window reclamation is unconfirmed"):
                worker.close()
            closed_worker = True
            assert not saved_domains[0].freed
            assert control.test_progress_get(68) == 0  # non-CCU poisoned lane refuses collective release
            assert control.test_progress_get(66) == 1  # one Host unmap
            assert control.test_progress_get(64) == 1  # one proven borrow release
            assert control.test_progress_get(43) == 0
        finally:
            control.test_progress_set(59, 1)
            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)
            if not closed_worker:
                with contextlib.suppress(RuntimeError):
                    worker.close()

    @pytest.mark.parametrize(
        "mode",
        ["progress-error", "finish-error", "reclaim-failure"],
        ids=["progress-error", "finish-error", "reclaim-failure"],
    )
    def test_l3_ccu_started_error_fences_until_peer_stop_and_releases_once(
        self, monkeypatch, kernel_symbol_runtime, mode
    ):
        from simpler import worker as worker_module  # noqa: PLC0415
        from simpler.task_interface import CommDomainHandle, TensorTransfer  # noqa: PLC0415

        monkeypatch.setattr(logging.getLogger("simpler"), "level", logging.WARNING)
        monkeypatch.setattr("simpler.ccu.runtime_build_identity", lambda: (b"\0" * 32, b"\0" * 32))
        control = _progress_control(monkeypatch, kernel_symbol_runtime, comm_lifecycle=True, host_map=True)

        worker = Worker(
            level=3,
            device_ids=[0, 1],
            num_sub_workers=0,
            platform="a5",
            runtime="tensormap_and_ringbuffer",
            pipeline_depth=2,
            launch_depth=2,
        )
        target = ChipCallable.build(
            signature=[ArgDirection.IN, ArgDirection.IN, ArgDirection.SCALAR],
            func_name="ccu_domain_fail",
            binary=b"\0",
            children=[],
            ccu_modules=[b"ccu_mod"],
        )
        handle = worker.register(target)
        worker.init()
        operand, host_buf = worker.device_memory(worker_id=0).malloc(4), worker.create_buffer(64)
        saved_domains: list[CommDomainHandle] = []
        closed_worker = False
        try:
            control.test_progress_set(56, 1)  # PROVE_LAST_USE_ON_ERROR_FINALIZE
            control.test_progress_set(57, 0 if mode == "reclaim-failure" else 1)  # FINALIZE_ORDINAL1_GATE_ON_CALL
            if mode == "finish-error":
                control.test_progress_set(75, -1005)  # CCU_FINISH_RC
            else:
                control.test_progress_set(18, 507018)
                control.test_progress_set(32, 507018)
            control.test_progress_set(76, -1005 if mode == "reclaim-failure" else 0)  # CCU_RECLAIM_RC
            control.test_progress_set(16, 1)

            def build_ccu_graph(orch, _args, cfg):
                dom = orch.allocate_domain(
                    name="ccu_dom",
                    members=[0, 1],
                    window_size=64,
                    workspace_engines=("ccu",),
                    retain_after_run=False,
                )
                saved_domains.append(dom)
                reg0 = dom.get_or_register_ccu(handle, ccu_id=0, worker=0)
                t_args = TaskArgs()
                t_args.add_tensor(operand.tensor((1,), DataType.INT32), TensorArgType.INPUT)
                t_args.add_tensor(
                    host_buf.tensor((16,), DataType.INT32), TensorArgType.INPUT, transfer=TensorTransfer.MAP
                )
                t_args.add_scalar(dom.device_context(0))
                orch.submit_next_level(handle, t_args, cfg, worker=0, ccu_bindings=(reg0,))

            first = worker.submit(build_ccu_graph)
            assert control.test_progress_wait(1, 1, 5000)

            results: list[str | BaseException | None] = []

            waiter = _delivery_waiter(first, results, daemon=True)
            waiter.start()
            if mode == "finish-error":
                control.test_progress_set(9, 1)  # physical END -> finish_ccu_run fails with -1005
            else:
                assert control.test_progress_wait(38, 1, 5000)
                control.test_progress_set(39, 507018)

            def await_deferred_state(expected: int) -> None:
                addr = worker_module._buffer_field_addr(
                    worker._chip_shms[0].buf, worker_module._OFF_DEFERRED_CLOSE_ACTIVE
                )
                dl = time.monotonic() + 5.0
                while worker_module._mailbox_load_i32(addr) != expected:
                    assert time.monotonic() < dl
                    threading.Event().wait(0.002)

            if mode == "reclaim-failure":
                waiter.join(5.0)
                assert not waiter.is_alive()
                assert len(results) == 1 and isinstance(results[0], RuntimeError) and "507018" in str(results[0])
                assert control.test_progress_wait(69, 1, 5000)  # CCU_STOP_CALLS
                await_deferred_state(worker_module._DEFERRED_CLOSE_FAILED)
                with pytest.raises(RuntimeError):
                    worker.close()
                closed_worker = True
                assert not saved_domains[0].freed
                assert control.test_progress_get(68) == 0  # healthy peer rank never entered collective release
                return

            assert control.test_progress_wait(58, 1, 5000)  # FINALIZE_ORDINAL1_ENTERED after peer-stop grant
            waiter.join(5.0)
            assert not waiter.is_alive()
            expected_err = "-1005" if mode == "finish-error" else "507018"
            assert len(results) == 1 and isinstance(results[0], RuntimeError) and expected_err in str(results[0])
            assert control.test_progress_get(59) == 0 and control.test_progress_get(69) == 1
            assert control.test_progress_get(68) == 0 and control.test_progress_get(64) == (
                1 if mode == "finish-error" else 0
            )
            assert worker._cleanup_journal.has_kind("domain-deferred")

            control.test_progress_set(59, 1)
            assert control.test_progress_wait(45, 1, 5000)
            await_deferred_state(0)
            # After proven CCU reclamation completes, explicit Host buffer close succeeds (P2-2).
            host_buf.close()
            assert host_buf.closed
            worker.close()
            closed_worker = True
            assert saved_domains[0].freed
            assert worker._cleanup_journal.empty
            assert control.test_progress_get(68) == 2 and control.test_progress_get(64) == 1
            assert control.test_progress_get(43) == 0
        finally:
            for slot in (59, 16, 3):
                control.test_progress_set(slot, 1)
            if not closed_worker:
                try:
                    worker.close()
                except Exception:  # noqa: BLE001
                    pass
            elif not host_buf.closed:
                try:
                    host_buf.close()
                except RuntimeError:
                    pass

    @pytest.mark.parametrize("requested_observation", [False, True], ids=["ordinary-poll", "requested-observation"])
    def test_l3_single_generic_observation_error_recovers_and_delivers_outputs(
        self, l3_progress_owner, requested_observation
    ):
        worker, control, handle = l3_progress_owner
        control.test_progress_set(71, 1)  # GENERIC_POLL_ONCE_ORDINAL1: inject single -1000
        first = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 1, 5000)
        if requested_observation:
            with pytest.raises(TimeoutError):
                first.wait(timeout=0.02)
            assert control.test_progress_wait(38, 1, 5000)
        else:
            deadline = time.monotonic() + 2.0
            while control.test_progress_get(71) != 0:
                assert time.monotonic() < deadline
                threading.Event().wait(0.001)
        assert not first.done
        control.test_progress_set(16, 1)
        control.test_progress_set(9, 1)
        first.wait(timeout=5.0)
        assert control.test_progress_get(21) == 1001

        control.test_progress_set(10, 1)
        second = _submit_progress_call(worker, handle)
        second.wait(timeout=5.0)
        assert control.test_progress_get(22) == 1002
        assert control.test_progress_get(4) == 2

    def test_l3_persistent_generic_verdict_probe_error_terminates_after_three_attempts(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        control.test_progress_set(18, 507018)
        control.test_progress_set(32, 507018)
        control.test_progress_set(39, -1010)  # SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING
        control.test_progress_set(73, 2)  # VERDICT_POLL_ERROR_ORDINAL1 = gated -1000
        control.test_progress_set(77, 1)  # VERDICT_POLL_ERROR_ALLOW = allow attempt 1
        control.test_progress_set(16, 1)
        first = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 1, 5000)
        try:
            with pytest.raises(TimeoutError):
                first.wait(timeout=0.05)
            # Attempt 1 fails with -1000 and stays retryable across intervening ordinary progress.
            assert control.test_progress_wait(74, 1, 5000)
            assert control.test_progress_wait(74, 2, 5000)  # second attempt entered after intervening progress
            assert not first.done
            # Allow attempt 2 to return -1000; run must still remain retryable.
            control.test_progress_set(77, 2)
            assert control.test_progress_wait(74, 3, 5000)  # third attempt entered after intervening progress
            assert not first.done
            # Allow attempt 3 to return -1000; third consecutive generic verdict error terminates the run.
            control.test_progress_set(77, 3)
            with pytest.raises(RuntimeError, match="507018"):
                first.wait(timeout=5.0)
            assert control.test_progress_get(74) == 3
        finally:
            control.test_progress_set(77, 10)
            control.test_progress_set(3, 1)

    def test_l3_wait_incomplete_stays_retryable_and_isolates_reused_cancel_word(
        self, monkeypatch, kernel_symbol_runtime
    ):
        from simpler import worker as worker_module  # noqa: PLC0415

        monkeypatch.setattr(logging.getLogger("simpler"), "level", logging.WARNING)
        control = _progress_control(monkeypatch, kernel_symbol_runtime, peer_cancel=True, pipeline_depth=1)

        worker = Worker(
            level=3,
            device_ids=[0],
            num_sub_workers=0,
            platform="a2a3sim",
            runtime="tensormap_and_ringbuffer",
            pipeline_depth=1,
            launch_depth=1,
        )
        handle = worker.register(
            ChipCallable.build(signature=[], func_name="wait_incomplete_cancel", binary=b"\0", children=[])
        )
        worker.init()
        try:
            # Part 1: SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE during verdict collection stays retryable.
            control.test_progress_set(39, -1010)  # SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING -> trigger verdict probe
            control.test_progress_set(72, 1)  # WAIT_INCOMPLETE_ONCE_ORDINAL1
            first = _submit_progress_call(worker, handle)
            assert control.test_progress_wait(1, 1, 5000)
            with pytest.raises(TimeoutError):
                first.wait(timeout=0.02)
            assert control.test_progress_wait(38, 1, 5000)
            deadline = time.monotonic() + 2.0
            while control.test_progress_get(72) != 0:
                assert time.monotonic() < deadline
                threading.Event().wait(0.001)
            assert not first.done
            control.test_progress_set(39, 0)
            control.test_progress_set(16, 1)
            control.test_progress_set(9, 1)
            first.wait(timeout=5.0)
            assert control.test_progress_get(21) == 1001

            # Part 2: A carrier surviving terminal _TASK_FAILED detaches from the mailbox entry's cancel word.
            entry0_cancel_addr = _MailboxProbe(worker, pipeline_depth=1).entry_cancel_addr(0)

            control.test_progress_set(54, 0)
            control.test_progress_set(52, 1)  # FINALIZE_ORDINAL2_GATE = 1
            control.test_progress_set(24, 507018)
            control.test_progress_set(12, 2)
            control.test_progress_set(18, 507018)
            control.test_progress_set(32, -1010)  # enable specific progress error path for ordinal 2

            second = _submit_progress_call(worker, handle)
            assert control.test_progress_wait(1, 2, 5000)
            with pytest.raises(TimeoutError):
                second.wait(timeout=0.02)
            assert control.test_progress_wait(38, 2, 5000)
            control.test_progress_set(10, -507018)  # specific progress failure -> early _TASK_FAILED + detach
            assert control.test_progress_wait(53, 1, 5000)  # FINALIZE_ORDINAL2_ENTERED
            with pytest.raises(RuntimeError, match="507018"):
                second.wait(timeout=5.0)
            # Keeping entry 0's cancel word at 1 across finalize unblock proves native detach ran.
            worker_module._mailbox_store_i32(entry0_cancel_addr, 1)
            control.test_progress_set(54, 1)  # FINALIZE_ORDINAL2_RELEASE
            assert control.test_progress_wait(45, 2, 5000)
            assert control.test_progress_get(70) == 0  # PEER_CANCEL_OBSERVED stays 0
            worker_module._mailbox_store_i32(entry0_cancel_addr, 0)
        finally:
            control.test_progress_set(54, 1)
            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)
            worker.close()

    @pytest.mark.parametrize("expire", [False, True], ids=["stream-recovers", "stream-times-out"])
    def test_l3_verdict_probe_services_control_while_stream_is_busy(self, l3_progress_owner, expire):
        worker, control, handle = l3_progress_owner
        backend_budget_ms = 40
        control.test_progress_set(39, -1010)  # SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING
        control.test_progress_set(48, 1)  # VERDICT_GATE_ENABLED
        control.test_progress_set(78, 4096)  # COMMITTED_DEVICE_MEMORY
        control.test_progress_set(81, backend_budget_ms)
        if expire:
            control.test_progress_set(56, 1)  # PROVE_LAST_USE_ON_ERROR_FINALIZE
            control.test_progress_set(57, 1)  # FINALIZE_ORDINAL1_GATE_ON_CALL

        first = _submit_progress_call(worker, handle)
        results = []
        waiter = _delivery_waiter(first, results, daemon=True)
        replies = []
        query = _committed_memory_query(worker, replies)
        waiter.start()
        try:
            assert control.test_progress_wait(49, 1, 5000)  # VERDICT_GATE_ENTERED
            query.start()
            query.join(5.0)
            assert not query.is_alive(), "child did not reply to control with a verdict pending"
            assert replies == [4096]
            assert not first.done
            assert control.test_progress_get(79) == 0  # VERDICT_GATE_SETTLED
            assert control.test_progress_get(4) == 0  # FINALIZE_CALLS
            if expire:
                # Advance the simulated SDK clock to the configured timeout
                # while the stream is busy and the CQE gate remains closed.
                control.test_progress_set(50, 2)
                waiter.join(5.0)
                assert not waiter.is_alive(), "the Run did not report the expired stream budget"
                assert len(results) == 1 and isinstance(results[0], RuntimeError) and "507046" in str(results[0])
                assert control.test_progress_get(82) == backend_budget_ms  # STREAM_SYNC_BUDGET_MS
                assert control.test_progress_get(74) == control.test_progress_get(80) == 1
                assert control.test_progress_wait(58, 1, 5000)  # FINALIZE_ORDINAL1_ENTERED
                assert control.test_progress_get(86) == 0  # ORDINAL1_FINALIZE_RETURNS
            else:
                control.test_progress_set(50, 1)  # VERDICT_GATE_RELEASE
                assert control.test_progress_wait(79, 1, 5000)
                control.test_progress_set(3, 1)
        finally:
            control.test_progress_set(50, 1)
            control.test_progress_set(3, 1)
            control.test_progress_set(59, 1)
            if query.ident is not None:
                query.join(5.0)
                assert not query.is_alive()
            waiter.join(5.0)
            assert not waiter.is_alive()
        if not expire:
            assert results == ["delivered"]
            assert control.test_progress_get(21) == 1001
            assert control.test_progress_get(4) == 1

    def test_l3_verdict_probe_acks_mailbox_frames_while_blocked(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        control.test_progress_set(18, 507018)  # strong wait result
        control.test_progress_set(32, 507018)  # execution wait result
        control.test_progress_set(39, -1010)  # SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING
        control.test_progress_set(48, 1)  # VERDICT_GATE_ENABLED
        control.test_progress_set(51, 507018)  # VERDICT_GATE_RC
        control.test_progress_set(56, 1)  # PROVE_LAST_USE_ON_ERROR_FINALIZE
        control.test_progress_set(57, 1)  # FINALIZE_ORDINAL1_GATE_ON_CALL
        probe = _MailboxProbe(worker, pipeline_depth=2)

        first = _submit_progress_call(worker, handle)
        results = []
        waiter = _delivery_waiter(first, results, daemon=True)
        second = None
        waiter.start()
        try:
            assert control.test_progress_wait(49, 1, 5000)  # VERDICT_GATE_ENTERED
            before = probe.entry_generations()
            second = _submit_progress_call(worker, handle)
            probe.wait_until(
                lambda: any(
                    gen > old and gen % 2 == 1 and consumed > 0
                    for gen, old, consumed in zip(probe.entry_generations(), before, probe.consumed_generations())
                )
                and probe.all_frames_idle(),
                fail_msg=lambda: f"successor frame not consumed: {probe.entry_generations()}, {probe.frame_states()}",
            )
            assert control.test_progress_get(80) == 0, "stream wait returned before the successor frame was consumed"
            assert not first.done

            control.test_progress_set(50, 1)
            assert control.test_progress_wait(58, 1, 5000)  # FINALIZE_ORDINAL1_ENTERED
            waiter.join(5.0)
            assert not waiter.is_alive()
            assert len(results) == 1 and isinstance(results[0], RuntimeError) and "507018" in str(results[0])
            assert control.test_progress_get(86) == 0  # first native carrier retained

            control.test_progress_set(59, 1)
            control.test_progress_set(3, 1)
            with pytest.raises(RuntimeError):
                second.wait(timeout=5.0)
            second = None
        finally:
            control.test_progress_set(50, 1)
            control.test_progress_set(59, 1)
            control.test_progress_set(3, 1)
            waiter.join(5.0)
            assert not waiter.is_alive()
            if second is not None:
                with contextlib.suppress(RuntimeError):
                    second.wait(timeout=5.0)

    @pytest.mark.parametrize("l3_progress_owner", ["operand-and-output"], indirect=True)
    def test_l3_verdict_probe_reports_sdk_error_before_cqe_and_diagnostics(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        operand = worker.device_memory(worker_id=0).malloc(4)
        output = worker.create_buffer(4)
        with output.host_view() as view:
            view[:] = b"keep"
        args = TaskArgs()
        args.add_tensor(operand.tensor((1,), DataType.INT32), TensorArgType.INPUT)
        args.add_tensor(output.tensor((1,), DataType.INT32), TensorArgType.OUTPUT)
        control.test_progress_set(39, -1010)  # SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING
        control.test_progress_set(48, 1)  # VERDICT_GATE_ENABLED
        control.test_progress_set(51, 507018)  # SDK stream error
        control.test_progress_set(56, 1)  # PROVE_LAST_USE_ON_ERROR_FINALIZE
        control.test_progress_set(78, 4096)  # COMMITTED_DEVICE_MEMORY
        control.test_progress_set(83, -103)  # device diagnostic detail

        first = worker.submit(lambda orch, _args, cfg: orch.submit_next_level(handle, args, cfg, worker=0))
        results = []
        replies = []
        waiter = _delivery_waiter(first, results, daemon=True)
        query = _committed_memory_query(worker, replies)
        waiter.start()
        try:
            assert control.test_progress_wait(49, 1, 5000)  # VERDICT_GATE_ENTERED
            assert control.test_progress_get(36) == 1  # operand borrow
            query.start()
            query.join(5.0)
            assert not query.is_alive(), "child did not reply while stream observation was pending"
            assert replies == [4096]
            assert not first.done

            control.test_progress_set(50, 1)  # SDK returns the configured error
            waiter.join(5.0)
            assert not waiter.is_alive()
            assert len(results) == 1 and isinstance(results[0], RuntimeError)
            assert "collect_native_run_verdict failed with code 507018" in str(results[0])
            assert control.test_progress_get(3) == 0  # CQE still pending
            assert control.test_progress_get(84) == 0  # no diagnostic read before last use
            assert control.test_progress_get(45) == control.test_progress_get(64) == 0
            assert control.test_progress_get(74) == control.test_progress_get(80) == 1
            control.test_progress_set(3, 1)  # late CQE
            assert control.test_progress_wait(84, 1, 5000)  # finalizer is reading diagnostics
            assert control.test_progress_get(87) == 0
            assert control.test_progress_get(45) == control.test_progress_get(64) == 0
            with pytest.raises(RuntimeError, match="collect_native_run_verdict failed with code 507018"):
                first.wait(timeout=5.0)
        finally:
            control.test_progress_set(50, 1)
            control.test_progress_set(3, 1)
            control.test_progress_set(85, 1)  # allow diagnostic read to finish
            if query.ident is not None:
                query.join(5.0)
                assert not query.is_alive()
            waiter.join(5.0)
            assert not waiter.is_alive()
        assert control.test_progress_wait(64, 1, 5000)  # PROVEN_BORROW_RELEASES
        with output.host_view() as view:
            assert bytes(view) == b"keep"
        worker.close()
        assert control.test_progress_get(84) == 1 and control.test_progress_get(87) == -103
        assert control.test_progress_get(45) == control.test_progress_get(62) == control.test_progress_get(64) == 1
        assert control.test_progress_get(21) == control.test_progress_get(43) == 0

    @pytest.mark.parametrize("l3_progress_owner", [(3, 1)], indirect=True)
    def test_l3_terminal_shutdown_acks_mailbox_while_prepared_abandon_blocks(self, l3_progress_owner):
        from simpler import worker as worker_module  # noqa: PLC0415

        worker, control, handle = l3_progress_owner
        probe = _MailboxProbe(worker, pipeline_depth=3)

        control.test_progress_set(52, 1)
        control.test_progress_set(29, 1)
        control.test_progress_set(9, 1)
        first = _submit_progress_call(worker, handle)
        observer_errors = []

        def wait_first():
            try:
                first.wait(timeout=10)
            except BaseException as error:  # noqa: BLE001 -- asserted after join
                observer_errors.append(error)

        observer = threading.Thread(target=wait_first, daemon=True)
        second = None
        third = None
        try:
            assert control.test_progress_wait(30, 1, 5000)
            control.test_progress_set(9, 0)
            observer.start()
            probe.wait_for_word(probe.request_word_addrs(), 1)
            second = _submit_progress_call(worker, handle)
            probe.wait_for_word(probe.frame_state_addrs(), worker_module._PREPARE_READY)
            control.test_progress_set(31, 1)
            assert control.test_progress_wait(0, 2, 5000)

            control.test_progress_set(18, 507018)
            control.test_progress_set(32, 507018)
            control.test_progress_set(39, 507018)
            assert control.test_progress_wait(53, 1, 5000)
            assert control.test_progress_get(54) == 0

            gens_before = probe.entry_generations()
            third = _submit_progress_call(worker, handle)
            probe.wait_until(
                lambda: (
                    (gens := probe.entry_generations())
                    and any(gen >= 7 and gen % 2 == 0 for gen in gens)
                    and any(gen > prev for gen, prev in zip(gens, gens_before))
                    and probe.all_frames_idle()
                ),
                fail_msg=lambda: (
                    f"third frame was not acknowledged while prepared B abandon blocked: "
                    f"gens={probe.entry_generations()}"
                ),
            )
            assert control.test_progress_get(54) == 0
            control.test_progress_set(54, 1)
            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)
            observer.join(5.0)
            assert not observer.is_alive()
            assert (
                len(observer_errors) == 1
                and isinstance(observer_errors[0], RuntimeError)
                and "507018" in str(observer_errors[0])
            )
            with pytest.raises(RuntimeError):
                second.wait(timeout=5.0)
            with pytest.raises(RuntimeError):
                third.wait(timeout=5.0)
        finally:
            control.test_progress_set(54, 1)
            control.test_progress_set(31, 1)
            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)
            if observer.ident is not None:
                observer.join(5.0)

    def test_l3_strong_observation_after_end_acks_mailbox_frames_while_blocked(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        probe = _MailboxProbe(worker, pipeline_depth=2)

        first = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 1, 5000)
        try:
            # Complete physical execution on first while gating simpler_wait_run (slot 16 == 0)
            # so the child publishes _TASK_ENDED and enters observation.
            control.test_progress_set(9, 1)
            assert control.test_progress_wait(2, 1, 5000)
            assert control.test_progress_get(16) == 0

            gens_before = probe.entry_generations()
            second = _submit_progress_call(worker, handle)
            probe.wait_until(
                lambda: any(
                    gen >= 5 and gen % 2 == 1 and consumed > 0
                    for gen, consumed in zip(probe.entry_generations()[1:], probe.consumed_generations()[1:])
                )
                and probe.all_frames_idle(),
                fail_msg=lambda: (
                    f"second frame was not acknowledged while strong observation blocked: "
                    f"gens={probe.entry_generations()}, consumed={probe.consumed_generations()}, "
                    f"frame_states={probe.frame_states()}"
                ),
            )
            assert probe.entry_generations()[0] == gens_before[0]
            assert control.test_progress_get(16) == 0
            control.test_progress_set(16, 1)
            control.test_progress_set(10, 1)
            first.wait(timeout=5.0)
            second.wait(timeout=5.0)
        finally:
            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)

    @pytest.mark.parametrize("l3_progress_owner", [(3, 1)], indirect=True)
    def test_l3_terminal_second_publish_acks_frame_reusing_failed_entry(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        probe = _MailboxProbe(worker, pipeline_depth=3)

        first = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 1, 5000)
        second = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(0, 2, 5000)
        third = None
        try:
            control.test_progress_set(57, 2)  # FINALIZE_ORDINAL1_GATE_ON_CALL = 2 (second publish loop)
            control.test_progress_set(18, 507018)
            control.test_progress_set(33, 507018)
            control.test_progress_set(16, 1)
            control.test_progress_set(9, -1)  # stop_progress = True via error_finish_deferred

            assert control.test_progress_wait(58, 1, 5000)  # FINALIZE_ORDINAL1_ENTERED
            gens_before: list[int] = []

            def _entry1_released() -> bool:
                nonlocal gens_before
                gens_before = probe.entry_generations()
                return gens_before[1] > 0 and gens_before[1] % 2 == 0

            probe.wait_until(
                _entry1_released,
                fail_msg=lambda: (
                    f"failed entry 1 was not released while second publish blocked: gens={probe.entry_generations()}"
                ),
            )

            third = _submit_progress_call(worker, handle)
            probe.wait_until(
                lambda: (
                    (gens := probe.entry_generations())[1] > gens_before[1]
                    and gens[1] % 2 == 0
                    and probe.all_frames_idle()
                ),
                fail_msg=lambda: (
                    f"third frame reusing failed entry 1 was not acknowledged: "
                    f"gens_before={gens_before}, gens={probe.entry_generations()}"
                ),
            )
            assert control.test_progress_get(59) == 0

            control.test_progress_set(33, 507018)
            control.test_progress_set(59, 1)
            with pytest.raises(RuntimeError, match="507018"):
                first.wait(timeout=5.0)
            with pytest.raises(RuntimeError):
                second.wait(timeout=5.0)
            with pytest.raises(RuntimeError):
                third.wait(timeout=5.0)
        finally:
            control.test_progress_set(33, 0)
            control.test_progress_set(59, 1)
            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)

    @pytest.mark.parametrize("via_run", [False, True], ids=["submit-wait", "synchronous-run"])
    def test_l2_retryable_native_wait_keeps_get_output(self, monkeypatch, kernel_symbol_runtime, via_run):
        worker, control, target = _l2_get_worker(monkeypatch, kernel_symbol_runtime)
        words = (ctypes.c_uint32 * 3)(11, 0, 22)
        output, args = _progress_output(worker, words)
        try:
            control.test_delay_get(701)
            from simpler.task_interface import NativeRunWaitIncomplete  # noqa: PLC0415

            with pytest.raises(TimeoutError) as raised:
                if via_run:
                    worker.run(target, args)
                else:
                    run = worker.submit(target, args)
                    run.wait()  # No Python deadline: the timeout comes from the native C ABI.
            assert type(raised.value) is NativeRunWaitIncomplete
            pending = raised.value.handle if via_run else run
            assert not pending.done and control.test_progress_get(4) == 0
            if via_run:
                assert control.test_progress_get(1) == 1
            with pytest.raises(RuntimeError, match="in-flight"):
                output.close()
            assert list(words) == [11, 0, 22]
            control.test_progress_set(16, 1)
            control.test_progress_set(9, 1)
            pending.wait()
            assert pending.done and list(words) == [11, 701, 22]

            if via_run:
                assert control.test_progress_get(1) == 1
                assert control.test_progress_get(4) == 1
            else:
                control.test_delay_get(834)
                next_run = worker.submit(target, args)
                control.test_progress_set(10, 1)
                next_run.wait()
                assert list(words) == [11, 834, 22]
                assert control.test_progress_get(4) == 2
            output.close()
            assert output.closed
        finally:
            control.test_progress_set(32, 0)
            control.test_progress_set(3, 1)
            worker.close()
            output.close()

    @pytest.mark.parametrize("second_rc", [0, 507018], ids=["healthy-recovers", "failed-delivers-error"])
    def test_l2_ended_wait_incomplete_retries_and_delivers_output(self, monkeypatch, kernel_symbol_runtime, second_rc):
        from simpler.task_interface import NativeRunWaitIncomplete  # noqa: PLC0415

        worker, control, target = _l2_get_worker(monkeypatch, kernel_symbol_runtime)
        words = (ctypes.c_uint32 * 3)(11, 0, 22)
        output, args = _progress_output(worker, words)
        try:
            control.test_progress_set(9, 1)
            control.test_progress_set(16, 1)
            control.test_progress_set(12, 1)
            control.test_progress_set(18, -1008)  # SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE
            run = worker.submit(target, args)
            with pytest.raises(NativeRunWaitIncomplete) as raised:
                run.wait()
            assert raised.value.handle is run
            assert run.done and not run._terminal
            assert control.test_progress_get(4) == 0
            assert control.test_progress_get(21) == 0
            with pytest.raises(RuntimeError, match="in-flight"):
                output.close()

            if second_rc != 0:
                control.test_progress_set(18, second_rc)
                with pytest.raises(RuntimeError, match=str(second_rc)):
                    run.wait()
                assert run._terminal
                assert control.test_progress_get(21) == 0
                assert control.test_progress_get(4) == 1
            else:
                run.wait()
                assert run.done and run._terminal
                assert control.test_progress_get(21) == 1001
                assert control.test_progress_get(4) == 1
                output.close()
                assert output.closed
        finally:
            control.test_progress_set(18, 0)
            control.test_progress_set(12, 0)
            control.test_progress_set(32, 0)
            control.test_progress_set(3, 1)
            worker.close()
            output.close()

    @pytest.mark.parametrize("terminal_error", [False, True], ids=["wait-incomplete", "terminal-error"])
    def test_l2_pre_admission_failure_keeps_successor_buffer_closeable(
        self, monkeypatch, kernel_symbol_runtime, terminal_error
    ):
        from simpler.task_interface import NativeRunWaitIncomplete, RunPreparationRefused  # noqa: PLC0415

        worker, control, target = _l2_get_worker(monkeypatch, kernel_symbol_runtime)
        words = (ctypes.c_uint32 * 3)(11, 0, 22)
        other_words = (ctypes.c_uint32 * 3)(33, 0, 44)
        third_words = (ctypes.c_uint32 * 3)(55, 0, 66)
        output, args = _progress_output(worker, words)
        other_buf = None
        third_buf = None
        try:
            if terminal_error:
                control.test_progress_set(18, 507018)
                first = worker.submit(target, args)
                control.test_progress_set(16, 1)
                control.test_progress_set(9, 1)
                with pytest.raises(RuntimeError, match="507018"):
                    first.wait()
            else:
                control.test_delay_get(701)
                run = worker.submit(target, args)
                with pytest.raises(NativeRunWaitIncomplete):
                    run.wait()
                second_run = worker.submit(target, args)

            other_buf, other_args = _progress_output(worker, other_words)
            with pytest.raises(RunPreparationRefused):
                worker.submit(target, other_args)

            other_buf.close()
            assert other_buf.closed
            if not terminal_error:
                third_buf = Buffer.wrap(
                    address=ctypes.addressof(third_words) + 4, nbytes=4, location=worker.device_location
                )
                third_buf.close()
                assert third_buf.closed

                control.test_progress_set(16, 1)
                control.test_progress_set(9, 1)
                control.test_progress_set(10, 1)
                run.wait()
                assert run.done and list(words) == [11, 701, 22]
                second_run.wait()
                assert second_run.done
                assert control.test_progress_get(4) == 2
                output.close()
                assert output.closed
        finally:
            control.test_progress_set(18, 0)
            control.test_progress_set(32, 0)
            control.test_progress_set(3, 1)
            worker.close()
            output.close()
            if other_buf is not None:
                other_buf.close()
            if third_buf is not None:
                third_buf.close()

    def test_l2_framework_predecessor_error_during_caller_stream_submit_keeps_buffer_closeable(
        self, monkeypatch, kernel_symbol_runtime
    ):
        from simpler.task_interface import RunPreparationRefused  # noqa: PLC0415

        runtime = kernel_symbol_runtime(borrowed=True, memory=True, progress=True, framework=True)
        control = ctypes.CDLL(str(runtime))
        assert control.test_progress_init() == 0
        control.test_invoke_native_submission.argtypes = [ctypes.c_void_p]
        control.test_invoke_native_submission.restype = ctypes.c_int
        ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
        bins = SimpleNamespace(
            host_path=runtime,
            aicpu_path=os.devnull,
            aicore_path=os.devnull,
            sdma_warmup_path=Path("/unread/sdma_warmup_kernel.o"),
        )
        _use_runtime_binaries(monkeypatch, bins)
        worker = Worker(level=2, device_id=0, platform="a2a3", runtime="tensormap_and_ringbuffer")
        target = worker.register(
            ChipCallable.build(signature=[ArgDirection.OUT], func_name="get", binary=b"\0", children=[])
        )
        worker.init(borrowed_context_generation=77)
        words = (ctypes.c_uint32 * 3)(11, 0, 22)
        other_words = (ctypes.c_uint32 * 3)(33, 0, 44)
        output, args = _progress_output(worker, words)
        other_buf = None
        first_handle = None
        try:
            control.test_progress_set(18, 507018)
            first_handle = worker.prepare_submission(target, args, caller_stream=0x1234)
            assert worker._chip_worker is not None  # noqa: SLF001 -- initialized above
            env = worker._chip_worker._execution_environment  # noqa: SLF001 -- test framework claim identity
            assert env[4]
            stream_owner = SimpleNamespace(raw=0x1234)
            first_handle._claim_framework_observation(
                stream_owner, (env[2], env[3], 0, 0x1234), lambda: stream_owner.raw
            )
            capsule = first_handle.native_handle
            api_ptr = ctypes.pythonapi.PyCapsule_GetPointer(capsule, b"simpler.NativeSubmission")
            assert control.test_invoke_native_submission(api_ptr) == 0

            control.test_progress_set(55, -1001)  # PTO_RUNTIME_ERR_UNSUPPORTED refuses joined launch
            control.test_progress_set(32, 507018)
            other_buf, other_args = _progress_output(worker, other_words)
            with pytest.raises(RunPreparationRefused, match="507018"):
                worker.submit(target, other_args, caller_stream=0x1234)

            assert not worker._source_context_failed
            other_buf.close()
            assert other_buf.closed
        finally:
            control.test_progress_set(55, 0)
            control.test_progress_set(18, 0)
            control.test_progress_set(32, 0)
            control.test_progress_set(3, 1)
            if first_handle is not None and not first_handle._terminal:
                try:
                    first_handle.cancel()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    first_handle._retire_framework(wait_for_own_completion=True)
                except Exception:  # noqa: BLE001
                    pass
            worker.close()
            output.close()
            if other_buf is not None:
                other_buf.close()

    def test_l2_late_cqe_reclaims_caller_buffer_on_repeat_wait(self, monkeypatch, kernel_symbol_runtime):
        runtime = kernel_symbol_runtime(borrowed=True, memory=True, progress=True, retryable_retention=True)
        control = ctypes.CDLL(str(runtime))
        control.test_progress_init.argtypes = []
        control.test_progress_init.restype = ctypes.c_int
        control.test_progress_set.argtypes = [ctypes.c_int, ctypes.c_int]
        control.test_progress_set.restype = None
        control.test_progress_get.argtypes = [ctypes.c_int]
        control.test_progress_get.restype = ctypes.c_int
        control.test_device_free_calls.argtypes = []
        control.test_device_free_calls.restype = ctypes.c_int
        assert control.test_progress_init() == 0
        bins = SimpleNamespace(host_path=runtime, aicpu_path=os.devnull, aicore_path=os.devnull)
        _use_runtime_binaries(monkeypatch, bins)
        worker = Worker(level=2, device_id=0, platform="a2a3sim", runtime="tensormap_and_ringbuffer")
        target = worker.register(
            ChipCallable.build(
                signature=[ArgDirection.OUT, ArgDirection.OUT], func_name="get_late_cqe", binary=b"\0", children=[]
            )
        )
        worker.init()
        words = (ctypes.c_uint32 * 3)(11, 0, 22)
        output = Buffer.wrap(address=ctypes.addressof(words) + 4, nbytes=4, location=worker.device_location)
        memory = worker.device_memory()
        dev_buf = memory.malloc(4)
        args = TaskArgs()
        args.add_tensor(Tensor(output, shapes=(1,), dtype=DataType.INT32), TensorArgType.OUTPUT)
        args.add_tensor(Tensor(dev_buf, shapes=(1,), dtype=DataType.INT32), TensorArgType.OUTPUT)
        freed_dev = False
        try:
            control.test_progress_set(56, 1)  # PROVE_LAST_USE_ON_ERROR_FINALIZE
            control.test_progress_set(18, 507018)
            control.test_progress_set(32, 507018)
            control.test_progress_set(33, -1010)
            control.test_progress_set(16, 1)
            run = worker.submit(target, args)
            with pytest.raises(RuntimeError, match="507018"):
                run.wait()

            assert control.test_progress_get(60) == 1
            assert control.test_progress_get(61) == 0
            assert control.test_device_free_calls() == 0
            with pytest.raises(RuntimeError, match="in-flight"):
                output.close()
            with pytest.raises(RuntimeError, match="in-flight"):
                memory.free(dev_buf)

            # CQE / drain proof arrives after the first error wait.
            control.test_progress_set(33, 0)
            with pytest.raises(RuntimeError, match="507018"):
                run.wait()

            assert control.test_progress_get(61) == 1
            output.close()
            assert output.closed
            memory.free(dev_buf)
            freed_dev = True
            assert control.test_device_free_calls() == 1
        finally:
            control.test_progress_set(32, 0)
            control.test_progress_set(33, 0)
            control.test_progress_set(3, 1)
            if not freed_dev:
                try:
                    memory.free(dev_buf)
                except Exception:  # noqa: BLE001
                    pass
            worker.close()
            output.close()

    def test_run_handle_retained_wait_owner_identity_blocks_third_waiter_across_double_clear(self, monkeypatch):
        from simpler import worker as worker_module  # noqa: PLC0415

        first_cleared = threading.Event()
        second_entered = threading.Event()
        allow_first_reenter_clear = threading.Event()
        first_finished = threading.Event()
        release_second = threading.Event()
        third_checkpoint = threading.Event()
        third_wait_owner = None
        active_cleanups = 0
        max_concurrent_cleanups = 0
        calls_lock = threading.Lock()
        call_count = 0

        def fake_retry(_handle, _retained, _remaining):
            nonlocal active_cleanups, max_concurrent_cleanups, call_count
            with calls_lock:
                call_count += 1
                my_call = call_count
                active_cleanups += 1
                max_concurrent_cleanups = max(max_concurrent_cleanups, active_cleanups)
            try:
                if my_call == 2:
                    second_entered.set()
                    assert release_second.wait(5.0)
                elif my_call == 3:
                    third_checkpoint.set()
            finally:
                with calls_lock:
                    active_cleanups -= 1

        fake_worker = SimpleNamespace(_retry_retained_l2_cleanup=fake_retry)
        handle = worker_module.RunHandle(fake_worker, run_id=1, keepalive=())  # type: ignore[arg-type]
        handle._terminal = True
        handle._error = RuntimeError("cached native failure")
        handle._retained_l2_cleanup = SimpleNamespace()

        orig_clear = handle._clear_wait_owner
        first_tid: list[int] = []
        first_clears = 0

        def instrumented_clear(owner):
            nonlocal first_clears
            if first_tid and threading.get_ident() == first_tid[0]:
                first_clears += 1
                if first_clears == 1:
                    orig_clear(owner)
                    first_cleared.set()
                    assert allow_first_reenter_clear.wait(5.0)
                    return
            orig_clear(owner)

        handle._clear_wait_owner = instrumented_clear  # type: ignore[method-assign]

        original_wait = handle._cv.wait

        def observe_third_wait(timeout=None):
            nonlocal third_wait_owner
            third_wait_owner = handle._wait_in_progress
            third_checkpoint.set()
            return original_wait(timeout)

        def run_waiter(record_tid: bool, on_done: threading.Event | None = None):
            if record_tid:
                first_tid.append(threading.get_ident())
            try:
                handle.wait(timeout=5.0)
            except RuntimeError:
                pass
            finally:
                if on_done is not None:
                    on_done.set()

        third_finished = threading.Event()
        w1 = threading.Thread(target=run_waiter, args=(True, first_finished), daemon=True)
        w2 = threading.Thread(target=run_waiter, args=(False, None), daemon=True)
        w3 = threading.Thread(target=run_waiter, args=(False, third_finished), daemon=True)
        w1.start()
        try:
            assert first_cleared.wait(5.0)
            w2.start()
            assert second_entered.wait(5.0)
            with handle._cv:
                second_owner = handle._wait_in_progress
                assert second_owner
            # Let waiter 1 execute its exception-handler second clear while waiter 2 owns cleanup.
            allow_first_reenter_clear.set()
            assert first_finished.wait(5.0)
            monkeypatch.setattr(handle._cv, "wait", observe_third_wait)
            w3.start()
            assert third_checkpoint.wait(5.0), "third waiter did not reach the condition wait or cleanup"
            with handle._cv:
                assert third_wait_owner is second_owner, "first waiter's second clear evicted second waiter's election"
                assert handle._wait_in_progress is second_owner
                assert not third_finished.is_set()
        finally:
            allow_first_reenter_clear.set()
            release_second.set()
            for waiter in (w1, w2, w3):
                if waiter.ident is not None:
                    waiter.join(5.0)
        assert not w1.is_alive() and not w2.is_alive() and not w3.is_alive()
        assert third_finished.is_set()
        assert max_concurrent_cleanups == 1
        assert call_count == 2

    @pytest.mark.parametrize("semantic_terminal_owner", [2], indirect=True, ids=["staged-grant2"])
    def test_refill_launches_before_a_predecessor_strong_observer(self, semantic_terminal_owner):
        worker, control, handle, _entry_state = semantic_terminal_owner

        def submit():
            return worker.submit(lambda orch, args, cfg: orch.submit_next_level(handle, TaskArgs(), worker=0))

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
        run = worker.submit(lambda orch, args, cfg: orch.submit_next_level(handle, TaskArgs(), worker=0))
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
            assert control.test_progress_get(21) == 0, "Program output escaped the blocked observer"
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
        if observed_rc:
            assert control.test_progress_wait(4, 1, 5000)
        assert control.test_progress_get(2) == control.test_progress_get(4) == 1
        assert control.test_progress_get(21) == (0 if observed_rc else 1001)
        worker.close()
        assert worker._lifecycle is _Lifecycle.CLOSED
        print(
            "SEMANTIC_TERMINAL_BRIDGE "
            + json.dumps(
                {
                    "grant": worker._pipeline_depth_request,
                    "observed_rc": observed_rc,
                    "physical_returns": control.test_progress_get(37),
                    "entry_before_observer_return": state_before,
                    "observations": control.test_progress_get(2),
                    "finalizes": control.test_progress_get(4),
                    "program_output": control.test_progress_get(21),
                },
                sort_keys=True,
            ),
            flush=True,
        )

    def test_chip_child_close_waits_for_observation(self, semantic_terminal_owner):
        worker, control, handle, _entry_state = semantic_terminal_owner
        control.test_progress_set(9, 1)
        run = worker.submit(lambda orch, args, cfg: orch.submit_next_level(handle, TaskArgs(), worker=0))
        assert control.test_progress_wait(1, 1, 5000)
        assert control.test_progress_wait(2, 1, 5000)
        assert control.test_progress_get(37) >= 1
        assert not run.done and control.test_progress_get(21) == 0
        close_wait_entered = threading.Event()
        errors = []

        def boundary(phase):
            if phase == "after_election":
                close_wait_entered.set()

        def release_observer():
            try:
                assert close_wait_entered.wait(5), "owner close did not drain its unwaited handle"
                assert worker._close_completion is not None and not worker._close_completion.done
                assert control.test_progress_get(4) == control.test_progress_get(21) == 0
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
        runtime = kernel_symbol_runtime(
            borrowed=True, memory=True, progress=True, workspace=True, finalize_failures=int(owner_refusal)
        )
        control = ctypes.CDLL(str(runtime))
        control.test_progress_set.argtypes = [ctypes.c_int, ctypes.c_int]
        control.test_progress_set.restype = None
        control.test_progress_get.argtypes = [ctypes.c_int]
        assert control.test_progress_init() == 0
        bins = SimpleNamespace(host_path=runtime, aicpu_path=os.devnull, aicore_path=os.devnull)
        _use_runtime_binaries(monkeypatch, bins)
        worker = Worker(level=2, device_id=0, platform="a2a3sim", runtime="tensormap_and_ringbuffer")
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
            with pytest.raises(RuntimeError, match="wait_native_run_completion failed with code 507015"):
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
            assert control.test_progress_get(21) == 0, "a failed call must not deliver HOST output"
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
        runtime = kernel_symbol_runtime(
            borrowed=True, memory=True, progress=True, workspace=True, finalize_failures=int(not carrier_destroyed)
        )
        control = ctypes.CDLL(str(runtime))
        control.test_progress_set.argtypes = [ctypes.c_int, ctypes.c_int]
        control.test_progress_get.argtypes = [ctypes.c_int]
        assert control.test_progress_init() == 0
        bins = SimpleNamespace(host_path=runtime, aicpu_path=os.devnull, aicore_path=os.devnull)
        _use_runtime_binaries(monkeypatch, bins)
        worker = Worker(level=2, device_id=0, platform="a2a3sim", runtime="host_build_graph")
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

    @pytest.mark.parametrize("reject_prepare", [False, True])
    def test_chip_child_owns_native_runtime_and_finalizes_once(
        self, monkeypatch, kernel_symbol_runtime, reject_prepare
    ):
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

        def serve(native, *_args, prepared, **_kwargs):
            assert isinstance(native, _ChipWorker)
            assert native.initialized
            assert native._execution_environment is not None
            assert native._execution_environment[4] is False
            assert prepared == {7}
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
        mailbox = memoryview(bytearray(worker_module.mailbox_size(2)))
        if reject_prepare:

            def fail_preparation(*_args, **_kwargs):
                raise RuntimeError("injected prepare failure")

            monkeypatch.setattr(worker_module, "_ensure_prepared", fail_preparation)
        worker_module._chip_process_loop(
            mailbox,
            bins,
            0,
            {7: target},
            {},
            {},
            worker_module.mint_owner_instance_id(),
            worker_module.mint_owner_instance_id(),
            worker_module.mint_owner_instance_id(),
            platform="a2a3sim",
            runtime="tensormap_and_ringbuffer",
        )
        assert observer.test_registrations() == registered + (not reject_prepare)
        assert observer.test_closes() == closed + 1
        assert len(flushed) == 1
        if reject_prepare:
            assert captured == []
            assert (
                worker_module._mailbox_load_i32(worker_module._buffer_field_addr(mailbox, worker_module._OFF_STATE))
                == worker_module._INIT_FAILED
            )
        else:
            assert len(captured) == 1
            assert not captured[0].initialized
            assert captured[0]._execution_environment is None

    def test_direct_worker_owns_native_chip_without_public_wrapper(self, monkeypatch, kernel_symbol_runtime):
        import simpler.worker as worker_module  # noqa: PLC0415

        runtime = kernel_symbol_runtime(borrowed=True, memory=True)
        observer = ctypes.CDLL(str(runtime))
        registered, unregistered, closed = (
            observer.test_registrations(),
            observer.test_unregistrations(),
            observer.test_closes(),
        )
        bins = SimpleNamespace(host_path=runtime, aicpu_path=os.devnull, aicore_path=os.devnull)
        _use_runtime_binaries(monkeypatch, bins)

        def refuse_wrapper():
            pytest.fail("direct L2 must not construct the public ChipWorker wrapper")

        monkeypatch.setattr(worker_module, "ChipWorker", refuse_wrapper, raising=False)
        owner = Worker(level=2, device_id=0, platform="a2a3sim", runtime="tensormap_and_ringbuffer")
        target = ChipCallable.build(signature=[], func_name="native_owner", binary=b"\0", children=[])
        handle = owner.register(target)
        try:
            owner.init()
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
        config = CallConfig()
        task_module._initialize_chip_runtime(
            fake,
            3,
            bins,
            log_level=30,
            prewarm_config=config,
            enable_sdma=True,
            collect_across_runs=True,
            workspace_budget_bytes=1234,
            manage_workspace=True,
            requested_pipeline_depth=4,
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
                True,
                "sim.so" if optional_paths else "",
                "warmup.o" if optional_paths else "",
                True,
                1234,
                True,
                4,
            )
        ]


class TestPublicWorkerBorrowed:
    @pytest.fixture
    def owner(self, monkeypatch, kernel_symbol_runtime, request):
        from simpler_setup import runtime_builder  # noqa: PLC0415

        options = getattr(request, "param", {})
        if isinstance(options, int):
            options = {"finalize_failures": options}
        budget = options.get("budget", 0)
        runtime = kernel_symbol_runtime(
            borrowed=True, finalize_failures=options.get("finalize_failures", 0), workspace=bool(budget)
        )
        observer = ctypes.CDLL(str(runtime))
        bins = SimpleNamespace(
            host_path=runtime,
            aicpu_path=os.devnull,
            aicore_path=os.devnull,
            sdma_warmup_path=Path("/unread/sdma_warmup_kernel.o"),
        )
        monkeypatch.setattr(runtime_builder, "RuntimeBuilder", lambda *_: SimpleNamespace(get_binaries=lambda _: bins))
        worker = Worker(
            level=2,
            device_id=0,
            platform="a2a3",
            runtime="tensormap_and_ringbuffer",
            **({"workspace_budget_bytes": budget} if budget else {}),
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

    def test_sdma_is_rejected_before_startup(self):
        worker = Worker(level=2, platform="a2a3", enable_sdma=True)
        with pytest.raises(ValueError, match="does not support SDMA"):
            worker.init(borrowed_context_generation=77)
        assert worker._lifecycle is _Lifecycle.NEW and worker._chip_worker is None
        worker.close()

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
        worker = Worker(level=2, platform="a2a3")
        with pytest.raises((TypeError, ValueError)):
            worker.init(borrowed_context_generation=generation)
        assert worker._lifecycle is _Lifecycle.NEW and worker._chip_worker is None
        worker.close()

    @pytest.mark.parametrize("options", [{"level": 3}, {"level": 2, "platform": "a2a3sim"}])
    def test_borrowed_context_does_not_cross_a_hierarchy_or_simulator(self, options):
        worker = Worker(**options)
        with pytest.raises(ValueError, match="direct L2|onboard"):
            worker.init(borrowed_context_generation=77)
        assert worker._lifecycle is _Lifecycle.NEW
        worker.close()

    def test_hierarchical_submit_refuses_a_process_local_stream(self):
        worker = Worker(level=3)
        with pytest.raises(ValueError, match="direct L2"):
            worker.submit(lambda *_: None, caller_stream=0x1234)
        assert worker._lifecycle is _Lifecycle.NEW
        worker.close()


class TestChipWorkerDeviceOwner:
    @pytest.mark.parametrize("first_borrowed", [False, True])
    @pytest.mark.parametrize("second_borrowed", [False, True])
    @pytest.mark.parametrize("different_runtime", [False, True])
    def test_same_device_refused_before_context_creation(
        self, kernel_symbol_runtime, first_borrowed, second_borrowed, different_runtime
    ):
        runtime = kernel_symbol_runtime(borrowed=True)
        other_runtime = kernel_symbol_runtime(borrowed=True, supported=1) if different_runtime else runtime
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
            assert not worker.initialized and worker.runtime_slot_count == 0
            assert worker.device_id == -1
            assert worker._execution_environment is None
            healthy = kernel_symbol_runtime(borrowed=borrowed)
            successor = _ChipWorker()
            successor.init(str(healthy), os.devnull, os.devnull, "", 0, **options)
            successor.finalize()
            worker.init(str(healthy), os.devnull, os.devnull, "", 0, **options)
            assert worker.initialized and worker.runtime_slot_count == 1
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
        owner = Worker(level=2)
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
            assert worker.initialized and worker.runtime_slot_count == 1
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
        owner = Worker(level=2)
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
        owner = Worker(level=2)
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
        owner = Worker(level=2)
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
        owner = Worker(level=2)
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
        owner = Worker(level=2)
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
        owner = Worker(level=2)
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
                owner.submit(None)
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
        worker = _ChipWorker()
        worker.init(str(runtime), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        assert worker.initialized
        assert worker._execution_environment is not None
        assert worker.runtime_slot_count == 1
        assert observer.test_borrowed_inits() == 1
        worker.finalize()
        assert not worker.initialized
        assert observer.test_closes() == 1
        assert observer.test_destroys() == 1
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
            assert worker.runtime_slot_count == 1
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
        assert worker.runtime_slot_count == 1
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
        assert worker.runtime_slot_count == 0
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
        assert worker.runtime_slot_count == 0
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
        assert worker.runtime_slot_count == 1
        assert observer.test_destroys() == 0
        with pytest.raises(RuntimeError, match="incomplete rollback"):
            worker.init(str(failing), os.devnull, os.devnull, "", 0, borrowed_context_generation=77)
        assert worker._execution_environment == environment
        worker.finalize()
        assert worker._execution_environment is None
        assert worker.runtime_slot_count == 0
        assert observer.test_destroys() == 1

    @pytest.mark.parametrize(
        "options",
        [
            {"borrowed_context_generation": 0},
            {"enable_sdma": True},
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
        assert worker.runtime_slot_count == 0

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
        assert worker.runtime_slot_count == 0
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
    def test_config_roundtrip(self):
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
        cfg.aicpu_thread_num = 2
        cfg.enable_chip_swimlane = 3
        cfg.enable_dump_args = 2
        cfg.enable_pmu = 5
        cfg.enable_dep_gen = True
        cfg.enable_scope_stats = True
        cfg.runtime_env.ring_task_window = [16, 32, 128, 256]
        cfg.runtime_env.ring_heap = [1024, 2048, 4096, 8192]
        cfg.runtime_env.ring_dep_pool = [64, 128, 256, 512]
        cfg.output_prefix = "/tmp/out"

        buf = bytearray(_OFF_CONFIG + _CFG_FMT.size)
        _CFG_FMT.pack_into(
            buf,
            _OFF_CONFIG,
            cfg.aicpu_thread_num,
            cfg.enable_chip_swimlane,
            int(cfg.enable_dump_args),
            cfg.enable_pmu,
            int(cfg.enable_dep_gen),
            int(cfg.enable_scope_stats),
            *cfg.runtime_env.ring_task_window,
            *cfg.runtime_env.ring_heap,
            *cfg.runtime_env.ring_dep_pool,
            cfg.output_prefix.encode(),
        )

        decoded = _read_config_from_mailbox(memoryview(buf))
        assert decoded.aicpu_thread_num == 2
        assert decoded.enable_chip_swimlane == 3
        assert decoded.enable_dump_args == 2
        assert decoded.enable_pmu == 5
        assert decoded.enable_dep_gen is True
        assert decoded.enable_scope_stats is True
        assert decoded.runtime_env.ring_task_window == [16, 32, 128, 256]
        assert decoded.runtime_env.ring_heap == [1024, 2048, 4096, 8192]
        assert decoded.runtime_env.ring_dep_pool == [64, 128, 256, 512]
        assert decoded.output_prefix == "/tmp/out"
        ranked = _read_config_from_mailbox(memoryview(buf), chip_rank=2, capture_index=7)
        assert ranked.output_prefix == "/tmp/out/rank2/d7"

        level_worker = Worker(level=3, num_sub_workers=0)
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

        unattached = Worker(level=3, num_sub_workers=0)
        attached = Worker(level=3, num_sub_workers=0)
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
                cfg.aicpu_thread_num,
                cfg.enable_chip_swimlane,
                int(cfg.enable_dump_args),
                cfg.enable_pmu,
                int(cfg.enable_dep_gen),
                int(cfg.enable_scope_stats),
                *cfg.runtime_env.ring_task_window,
                *cfg.runtime_env.ring_heap,
                *cfg.runtime_env.ring_dep_pool,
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
            _TASK_PROTOCOL_VERSION,
            _write_dispatch_identity_sidecar,
        )

        _write_dispatch_identity_sidecar(
            str(tmp_path),
            frame_identity=(_TASK_PROTOCOL_VERSION, 17, 1, 23, 41, 5, 2, 4),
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
def test_source_allocation_rollback_is_owned_until_close(tmp_path, kernel_symbol_runtime, acquire, release):
    """Run the real native allocation helper and Worker finalizer, with fake VMM driver calls."""
    source = tmp_path / "acl.c"
    source.write_text(
        "#include <stdlib.h>\n"
        "int aclInit(const char *s) { return 0; }\n"
        "int aclrtGetDevice(int *d) { *d = 4; return 0; }\n"
        "int aclrtGetCurrentContext(void **c) { *c = (void *)1; return 0; }\n"
        "int aclrtSetCurrentContext(void *c) { return 0; }\n"
        + "\n".join(
            f"int {name}(void) {{ abort(); }}"
            for name in (
                "aclrtSetDevice",
                "aclrtMemcpy",
                "aclrtMemGetAllocationGranularity",
                "aclrtMallocPhysical",
                "aclrtReserveMemAddress",
                "aclrtMapMem",
                "aclrtMemSetAccess",
                "aclrtMemExportToShareableHandle",
                "aclrtMemImportFromShareableHandle",
                "aclrtUnmapMem",
                "aclrtReleaseMemAddress",
                "aclrtFreePhysical",
            )
        )
    )
    library = tmp_path / "libascendcl.so"
    subprocess.run(["cc", "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
    runtime = kernel_symbol_runtime(shared_storage=True)
    program = r"""
import os, sys
import _task_interface as native
runtime, acquire, release = sys.argv[1:]
native._region_vmm_test_use_fake_driver()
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
    # Recovery uses only public owner finalization, not a private ledger handle.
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
