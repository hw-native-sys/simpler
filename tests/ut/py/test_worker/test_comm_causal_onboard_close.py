import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[3] / "vmm_stub"


def test_temporal_binary_trace_rejects_missing_duplicate_and_wrong_epoch():
    previous_path, previous_bytecode = list(sys.path), sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HARNESS))
    try:
        checks = runpy.run_path(str(HARNESS / "temporal_copy.py"))
        values = [0x564D4D54494D45, 1, os.getpid(), 1, 1, 100, 123, 8, 0, 4096, 31, 0, 0, 8192, 1, 31]
        packet = checks["PACKET"].pack(*values)
        assert checks["decode"](packet, os.getpid())[0]["operation"] == 100
        for invalid in (packet[:-1], packet + packet):
            with pytest.raises(RuntimeError, match="temporal-trace-(malformed|order)"):
                checks["decode"](invalid, os.getpid())
        values[4] = 2
        with pytest.raises(RuntimeError, match="temporal-trace-order"):
            checks["decode"](checks["PACKET"].pack(*values), os.getpid())
    finally:
        sys.path[:] = previous_path
        sys.dont_write_bytecode = previous_bytecode


def test_native_onboard_temporal_schedules_and_intended_cause_controls():
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    environment.pop("LD_PRELOAD", None)
    script = """
import ctypes, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
from temporal_copy import clean_trials, negative_trials, self_tests, trial
from driver import own_fds, parent_clean
original = dict(os.environ)
before = own_fds()
clean_trials()
negative_trials()
self_tests(trial('post', 'from'))
assert own_fds() == before
parent_clean(original)
try:
    ctypes.CDLL(None).vmm_temporal_state
except AttributeError:
    pass
else:
    raise AssertionError('gate leaked into controller')
print('TEMPORAL_SELFTEST_COMPLETE')
"""
    result = subprocess.run([sys.executable, "-c", script, str(HARNESS)], env=environment,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert result.stdout.splitlines() == ["TEMPORAL_SELFTEST_COMPLETE"], (result.stdout, result.stderr)
    assert "VMM_STUB " not in result.stdout
