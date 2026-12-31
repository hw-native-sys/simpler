# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Production A2/A3 Fabric and IPC initialization rollback with stateful ACL mocks."""

import os
import subprocess
from pathlib import Path

import pytest

from simpler_setup.pto_isa import ensure_pto_isa_root

ROOT = Path(__file__).resolve().parents[5]

# The fixture compiles the A2/A3 production host path against the CANN headers.
pytestmark = [pytest.mark.requires_toolkit, pytest.mark.platforms(["a2a3"])]


@pytest.fixture(scope="module")
def a2a3_lifecycle_binary(tmp_path_factory):
    build = tmp_path_factory.mktemp("a2a3_lifecycle")
    cann = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
    if not (cann / "include/acl/acl.h").exists():
        pytest.skip("A2/A3 host fixture requires CANN headers (no device)")
    replacements = {
        "pto/comm/async/sdma/sdma_workspace_manager.hpp": "unused_sdma_workspace_manager.h",
        "pto/comm/async/rdma/rdma_workspace_manager.hpp": "a3_rdma_domain_provider.h",
        "pto/comm/async/rdma/backends/in_die/in_die_device.hpp": "a3_rdma_domain_device.h",
    }
    for target, source in replacements.items():
        header = build / target
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text((ROOT / "tests/ut/py/support" / source).read_text())
    (build / "pto/pto-inst.hpp").write_text("#pragma once\n")
    log = build / "common/unified_log.h"
    log.parent.mkdir()
    log.write_text(
        "#pragma once\n"
        + "".join(f"#define LOG_{level}(...) ((void)0)\n" for level in ("ERROR", "WARN", "INFO", "DEBUG"))
    )
    isa = Path(ensure_pto_isa_root())
    includes = [
        build,
        isa / "include",
        isa / "pkg_inc",
        isa / "kernels/include",
        cann / "include",
        cann / "pkg_inc/base",
        ROOT / "src/common",
        ROOT / "src/common/worker",
        ROOT / "src/common/platform/include",
        ROOT / "src/common/task_interface",
        ROOT / "src/a2a3/platform/include",
        ROOT / "src/a2a3/platform/onboard/host",
    ]
    binary = build / "a2a3_lifecycle"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-UNDEBUG",
            "-DPTO_NPU_ARCH_A2A3",
            "-DPTO_COMM_WORKSPACE_RDMA_SUPPORTED=1",
            "-ffunction-sections",
            "-fdata-sections",
            "-Wl,--gc-sections",
            "-Wl,--wrap=rename,--wrap=mmap",
            *[f"-I{p}" for p in includes],
            str(Path(__file__).with_name("a2a3_domain_lifecycle_host.cpp")),
            "-ldl",
            "-pthread",
            "-lrt",
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return binary


@pytest.mark.parametrize("transport", ["fabric", "ipc"])
@pytest.mark.parametrize(
    "scenario",
    [
        "success",
        "late_import",
        "early_get_device",
        "peer_import",
        "peer_reserve",
        "peer_map",
        "release_then_abort",
        "abort_other_pending",
    ],
)
def test_a2a3_domain_lifecycle(a2a3_lifecycle_binary, transport, scenario):
    subprocess.run([str(a2a3_lifecycle_binary), transport, scenario], check=True, timeout=5)


@pytest.mark.parametrize(
    "transport,scenario",
    [
        ("fabric", "global_success"),
        ("ipc", "global_success"),
        ("ipc", "global_remapped_peer"),
        ("ipc", "global_peer_lookup_error"),
        ("fabric", "global_alloc_error"),
        ("fabric", "global_export_error"),
        ("fabric", "global_import_error"),
        ("ipc", "global_import_error"),
    ],
)
def test_a2a3_global_domain(a2a3_lifecycle_binary, transport, scenario):
    subprocess.run([str(a2a3_lifecycle_binary), transport, scenario], check=True, timeout=5)


def test_a2a3_fallback_stops_when_cleanup_reports_an_error_after_consumption(a2a3_lifecycle_binary):
    subprocess.run([str(a2a3_lifecycle_binary), "ipc", "fallback_cleanup"], check=True, timeout=5)


@pytest.mark.parametrize("transport", ["fabric", "ipc"])
def test_a2a3_mapped_owner_needs_no_explicit_access_grant(a2a3_lifecycle_binary, transport):
    subprocess.run([str(a2a3_lifecycle_binary), transport, "map_grants_access"], check=True, timeout=5)


@pytest.mark.parametrize(
    "scenario",
    [
        "host_reserve_failure",
        "host_register_failure",
        "host_unregister_failure",
        "host_borrow_sdma",
        "host_borrowed_windows",
        "host_name_collision",
        "host_sdma_unsupported",
        "host_sdma_capability_failure",
        "host_sdma_device_failure",
        "host_notify_release",
        "host_notify_abort",
        "host_notify_destroy",
    ],
)
def test_a2a3_host_domain_registration_lifecycle(a2a3_lifecycle_binary, scenario):
    subprocess.run([str(a2a3_lifecycle_binary), "fabric", scenario], check=True, timeout=5)


@pytest.mark.parametrize(
    "scenario",
    [
        "barrier_pending",
        "barrier_switch",
        "barrier_get_error",
        "barrier_submit_error",
        "barrier_partial_submit",
        "barrier_partial_submit_timeout",
        "barrier_restore_error",
        "barrier_timeout",
        "barrier_aicpu_error",
    ],
)
def test_a2a3_barrier_completion(a2a3_lifecycle_binary, scenario):
    subprocess.run([str(a2a3_lifecycle_binary), "fabric", scenario], check=True, timeout=5)


@pytest.mark.parametrize(
    "scenario", ["destroy_success", "destroy_root_failure", "destroy_follower_failure", "destroy_root_mapping_failure"]
)
def test_a2a3_destroy_handshake(a2a3_lifecycle_binary, scenario):
    subprocess.run([str(a2a3_lifecycle_binary), "fabric", scenario], check=True, timeout=5)


def test_a2a3_destroy_preserves_device_free_errors(a2a3_lifecycle_binary):
    subprocess.run([str(a2a3_lifecycle_binary), "fabric", "destroy_device_free_and_marker"], check=True, timeout=5)
