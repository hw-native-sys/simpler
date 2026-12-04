import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

HARNESS = Path(__file__).resolve().parents[3] / "vmm_stub"


@pytest.mark.parametrize("cut, expected", (("1", "events_read, events_write = os.pipe()"),
                                          ("3", "continue_read, continue_write = os.pipe()"),
                                          ("5", "tap_read, tap_write = os.pipe()"),
                                          ("7", "self.process = subprocess.Popen("),
                                          ("diagnostic", None),
                                          ("diagnostic-partial", None)))
def test_controller_faults_restore_resources_before_sandbox_exit(cut, expected):
    original = dict(os.environ)
    result = subprocess.run([sys.executable, str(HARNESS / "controller_selftest.py"), "--cut", cut],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    observed = json.loads(result.stdout)
    assert observed["fd_inventory_restored"]
    assert observed["environment_unchanged"]
    assert observed["retained_caller_preserved"]
    assert observed["recovery"]["class"] == "controller-only-subprocess"
    if expected is not None:
        assert observed["fault"] == "EMFILE"
        assert observed["reached"]["stage"].startswith(expected)
        assert observed["limit_restored"] and observed["children_restored"]
    elif cut == "diagnostic":
        assert observed["fault"] == "diagnostic-EISDIR"
        assert observed["reached"]["body_failure_preserved"]
        assert observed["owned_child_reaped"]
        assert not observed["interrupted_execution_accepted"]
    else:
        assert observed["fault"] == "diagnostic-EFBIG"
        assert observed["reached"]["stage"] == "peer-transcript"
        assert observed["reached"]["body_failure_preserved"]
        assert observed["reached"]["append_headroom"] > 0
        assert observed["limit_restored"] and observed["signal_restored"]
        assert observed["failed_append_rolled_back"] and observed["recovery_jsonl_valid"]
        assert observed["owned_child_reaped"]
        assert not observed["interrupted_execution_accepted"]
    assert dict(os.environ) == original
