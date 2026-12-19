import os
import runpy
import subprocess
import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[3] / "vmm_stub"


def test_native_rejection_assertions_reject_missing_wrong_and_dispatched_observations():
    previous_path, previous_bytecode = list(sys.path), sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HARNESS))
    try:
        checks = runpy.run_path(str(HARNESS / "rejection_copy.py"))
        host = bytes(range(128)).hex()
        state = {slot: {"leases": 0, "closing": False, "cleanup": ""} for slot in ("target", "sibling")}
        before = dict(armed=1, entries=2, snapshot={"resources": [2, 2, 2]},
                      identities={"target": [1, 4096, 8192], "sibling": [2, 12288, 16384]},
                      fds={"7": {"ino": 99}}, backing={"a": "0102", "b": "0304"}, request={"host": host})
        frame = dict(before, native="/compiled/_task_interface.so", events=[], state=state,
                     invocation=dict(completed=True, callable="_host_vmm_copy_to", native="/compiled/_task_interface.so",
                                     handle=1, generation=[1, 4096, 8192], offset=0, count=0, pointer=32768,
                                     host_size=128, host_offset=17, exception=checks["RANGE_ERROR"],
                                     host_before=host, host_after=host))
        checks["self_tests"](dict(frame=frame, before=before, direction="to", offset=0, count=0))
        assert checks["requests"](8192, "minimal") == [("empty", 0, 0), ("beyond_end", 8193, 1),
                                                      ("excess_count", 8191, 2)]
        assert ("max_count", 1, 2**64 - 1) in checks["requests"](8192, "interleaved")
    finally:
        sys.path[:] = previous_path
        sys.dont_write_bytecode = previous_bytecode


def test_native_open_mapping_rejection_recovery_and_reached_entry_sentry():
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONFAULTHANDLER="1")
    environment.pop("LD_PRELOAD", None)
    script = """
import ctypes, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
from rejection_copy import run
from driver import own_fds, parent_clean
original, before = dict(os.environ), own_fds()
run()
assert own_fds() == before
parent_clean(original)
try:
    ctypes.CDLL(None).vmm_copy_sentry_armed
except AttributeError:
    pass
else:
    raise AssertionError('copy sentry leaked into controller')
print('NATIVE_REJECTION_SELFTEST_COMPLETE')
"""
    result = subprocess.run([sys.executable, "-c", script, str(HARNESS)], env=environment,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert result.stdout.splitlines() == ["NATIVE_REJECTION_SELFTEST_COMPLETE"], (result.stdout, result.stderr)
    assert "VMM_STUB " not in result.stdout
