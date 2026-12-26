"""Session setup for tests that depend on the generated vmm_stub artifacts.

The CPU sweep runs ``pytest tests/ut -m "not requires_hardware and not
requires_toolkit"`` on a fresh checkout, so the ``tests/vmm_stub/.build``
tree does not exist unless something builds it. Build the stub once per
session when any dependent test is selected; on hosts where the build
cannot run (non-Linux or no C compiler), skip only those tests instead
of failing the whole sweep.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[2] / "vmm_stub"

STUB_DEPENDENT = {
    "test_comm_causal_onboard_close.py",
    "test_comm_controller_failure_atomicity.py",
    "test_comm_kernel_lifetime_relay.py",
    "test_comm_kernel_vma_conservation.py",
    "test_comm_native_copy_error_completion.py",
    "test_comm_native_copy_rejection.py",
    "test_comm_native_output_attribution.py",
    "test_comm_native_output_token_lifetime.py",
    "test_comm_resource_history_equivalence.py",
    "test_comm_resource_history_recovery.py",
    "test_comm_spatial_copy_framing.py",
}


def _stub_ready() -> bool:
    return (HARNESS / ".build" / "normal" / "libascendcl.so").is_file()


def _build_stub() -> None:
    if sys.platform != "linux" or shutil.which("cc") is None:
        return
    subprocess.run(
        ["bash", str(HARNESS / "build_stub.sh")],
        cwd=str(HARNESS),
        check=False,
        capture_output=True,
        timeout=300,
    )


def pytest_collection_modifyitems(config, items):
    dependent = [
        item for item in items if Path(str(item.fspath)).name in STUB_DEPENDENT
    ]
    if not dependent:
        return
    if not _stub_ready():
        _build_stub()
    if _stub_ready():
        return
    skip = pytest.mark.skip(
        reason="vmm_stub artifacts unavailable: build_stub.sh needs Linux and a C compiler"
    )
    for item in dependent:
        item.add_marker(skip)
