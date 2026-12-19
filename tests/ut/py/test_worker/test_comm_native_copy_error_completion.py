import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[3] / "vmm_stub"
EXPECTED = (
    "import_clean", "close_clean", "stub_armed", "abi_surface", "native_grant_sensitivity",
    "acquisition_rollback", "live_sibling_recovery", "shared_backing_visibility", "fd_ownership",
    "cross_process_lifetime", "oracle_negative_controls", "resource_history_equivalence",
    "native_copy_rejection_noninterference", "native_copy_error_completion", "parent_isolation",
)


def test_copy_error_binary_trace_and_literal_registry():
    previous_path, previous_bytecode = list(sys.path), sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HARNESS))
    try:
        checks = runpy.run_path(str(HARNESS / "error_copy.py"))
        protocol = runpy.run_path(str(HARNESS / "protocol.py"))
        assert protocol["CASES"] == EXPECTED
        intent_factory = checks["trial_intent"]
        for direction in ("to", "from"):
            for effect in ("before", "after"):
                fault = intent_factory(direction, effect, "closing", "fault")
                clean = intent_factory(direction, effect, "closing", "clean")
                masked = intent_factory(direction, effect, "closing", "mask")
                assert fault.park and clean.park and masked.park
                assert fault.cut_transfer == clean.cut_transfer == masked.cut_transfer == (effect == "after")
                assert clean.final_transfer
                assert fault.final_transfer == masked.final_transfer == (effect == "after")
                assert masked.exposed_status == 0 and masked.require_exception
                with pytest.raises(AttributeError):
                    fault.exposed_status = 0
                missed = intent_factory(direction, effect, "open", "miss")
                assert missed.fault_events == 0 and missed.require_fault and missed.final_transfer
                omitted = intent_factory(direction, effect, "open", "fault", True)
                assert not omitted.recovery_delegate and omitted.require_exception
        with pytest.raises(RuntimeError, match="copy-error-request"):
            intent_factory("to", "before", "closing", "miss")
        report = "\n".join("VMM_STUB " + name + " PASS" for name in EXPECTED)
        validate = protocol["validate_report"]
        assert validate(report, 0, EXPECTED)
        assert not validate(report.replace("native_copy_error_completion PASS", "native_copy_error_completion FAIL"), 0, EXPECTED)
        for invalid, status in ((report, 1), (report + "\nVMM_STUB import_clean PASS", 0),
                                (report.replace("native_copy_error_completion", "unknown"), 0),
                                (report.replace("VMM_STUB native_copy_error_completion PASS", ""), 0),
                                (report.replace("PASS", "BROKEN", 1), 0)):
            with pytest.raises(RuntimeError):
                validate(invalid, status, EXPECTED)
        values = [0x564D4D455252, 1, os.getpid(), 1, 1, 100, 123, 11, 731,
                  4096, 31, 0, 0, 8192, 1, 31, 1, 0, 731, 7]
        packet = checks["PACKET"].pack(*values)
        event = checks["decode"](packet, os.getpid())[0]
        assert (event["rc"], event["delegated"], event["delegate_result"], event["configured"], event["generation"]) == (731, 1, 0, 731, 7)
        for invalid in (packet[:-1], packet + packet):
            with pytest.raises(RuntimeError, match="copy-error-trace-(malformed|order)"):
                checks["decode"](invalid, os.getpid())
    finally:
        sys.path[:] = previous_path
        sys.dont_write_bytecode = previous_bytecode


def test_runner_preserves_completed_failures_and_rejects_missing_or_interrupted_reports(tmp_path):
    harness = tmp_path / "tests" / "vmm_stub"
    harness.mkdir(parents=True)
    for name in ("run.sh", "protocol.py"):
        shutil.copyfile(HARNESS / name, harness / name)
    report = "".join("VMM_STUB " + name + " PASS\n" for name in EXPECTED)
    semantic_failure = report.replace("native_copy_error_completion PASS", "native_copy_error_completion FAIL")
    trials = (
        (report, 0, True),
        (semantic_failure, 0, True),
        ("", 0, False),
        (report.replace("VMM_STUB native_copy_error_completion PASS\n", ""), 0, False),
        (report + "VMM_STUB import_clean PASS\n", 0, False),
        (report.replace("native_copy_error_completion", "unknown"), 0, False),
        (report.replace("PASS", "BROKEN", 1), 0, False),
        (report, 7, False),
        ("", 3, False),
    )
    environment = dict(os.environ, VMM_VENV=sys.prefix, PYTHONDONTWRITEBYTECODE="1")
    environment.pop("LD_PRELOAD", None)
    for stdout, driver_status, complete in trials:
        script = ("import sys\nsys.stdout.write(" + repr(stdout) + ")\n"
                  "sys.stderr.write('runner-regression-diagnostic\\n')\n"
                  "raise SystemExit(" + str(driver_status) + ")\n")
        (harness / "driver.py").write_text(script)
        result = subprocess.run(["bash", str(harness / "run.sh")], env=environment,
                                capture_output=True, text=True, timeout=15)
        assert (result.returncode == 0) is complete, (stdout, result.stdout, result.stderr)
        assert result.stdout == stdout
        assert result.stderr.startswith("runner-regression-diagnostic\n")
        assert (harness / ".build/runner.stdout").read_text() == stdout
        assert (harness / ".build/runner.stderr").read_text() == "runner-regression-diagnostic\n"
        assert (harness / ".build/runner.status").read_text() == str(driver_status) + "\n"
        if driver_status:
            assert result.returncode == driver_status


def test_native_copy_error_effect_recovery_close_and_matched_masking_controls():
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    environment.pop("LD_PRELOAD", None)
    script = """
import ctypes, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
from error_copy import run
from driver import own_fds, parent_clean
original, before = dict(os.environ), own_fds()
run()
assert own_fds() == before
parent_clean(original)
try:
    ctypes.CDLL(None).vmm_error_state
except AttributeError:
    pass
else:
    raise AssertionError('error interposer leaked into controller')
print('COPY_ERROR_SELFTEST_COMPLETE')
"""
    result = subprocess.run([sys.executable, "-c", script, str(HARNESS)], env=environment,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert result.stdout.splitlines() == ["COPY_ERROR_SELFTEST_COMPLETE"], (result.stdout, result.stderr)
    assert "VMM_STUB " not in result.stdout
