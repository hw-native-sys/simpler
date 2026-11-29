import runpy
import sys
from pathlib import Path

import pytest

EXPECTED = (
    "import_clean", "close_clean", "stub_armed", "abi_surface", "native_grant_sensitivity",
    "acquisition_rollback", "live_sibling_recovery", "shared_backing_visibility", "fd_ownership",
    "cross_process_lifetime", "oracle_negative_controls", "resource_history_equivalence",
    "native_copy_rejection_noninterference", "native_copy_error_completion", "parent_isolation",
)
HARNESS = Path(__file__).resolve().parents[3] / "vmm_stub"


@pytest.fixture(scope="module")
def protocol():
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        return runpy.run_path(str(HARNESS / "protocol.py"))
    finally:
        sys.dont_write_bytecode = previous


def good_report():
    return "\n".join("VMM_STUB " + name + " PASS" for name in EXPECTED)


def test_literal_registry_and_valid_fail(protocol):
    assert protocol["CASES"] == EXPECTED
    validate = protocol["validate_report"]
    assert validate(good_report(), 0, EXPECTED)
    assert not validate(good_report().replace("close_clean PASS", "close_clean FAIL"), 0, EXPECTED)


@pytest.mark.parametrize("defect", ("missing", "duplicate", "spaced_duplicate", "unknown", "malformed", "interrupted", "short"))
def test_report_rejects_bad_protocol(protocol, defect):
    text = good_report()
    status = 0
    if defect == "missing":
        text = text.replace("VMM_STUB fd_ownership PASS", "")
    elif defect == "duplicate":
        text += "\nVMM_STUB fd_ownership PASS"
    elif defect == "spaced_duplicate":
        text += "\n VMM_STUB fd_ownership PASS "
    elif defect == "unknown":
        text = text.replace("fd_ownership", "invented_case")
    elif defect == "malformed":
        text = text.replace("fd_ownership PASS", "fd_ownership PASS extra")
    elif defect == "interrupted":
        status = 1
    elif defect == "short":
        text = "\n".join(text.splitlines()[:3])
    with pytest.raises(protocol["Discrepancy"]):
        protocol["validate_report"](text, status, EXPECTED)


def test_asserted_ack_identity_bytes_and_missed_fault_rejections(protocol):
    reject = protocol["reject"]
    reject(lambda: protocol["check_ack"]({}, 1, "read"), "peer-ack-order")
    valid = {"seq": 1, "cmd": "read", "ok": True, "snapshot": {}, "inventory": {}}
    protocol["check_ack"](valid, 1, "read")
    reject(lambda: protocol["check_ack"](valid, 2, "read"), "peer-ack-order")
    reject(lambda: protocol["check_ack"](dict(valid, snapshot=None), 1, "read"), "peer-ack-malformed")
    reject(lambda: protocol["check_identity"]([1, 2, 3], [1, 2, 4]), "resource-identity")
    reject(lambda: protocol["check_bytes"](b"bad", b"expected"), "external-bytes")
    initial = {"attempts": [], "successes": [], "hits": 0, "errors": 0, "resources": [0, 0, 0]}
    reject(lambda: protocol["transition"](initial, initial, ["import"], [], hits=1), "resource-transition")


@pytest.mark.parametrize("identity", (None, {}, [], [1], [1, 2], [1, 2, 3, 4],
                                      [True, 2, 3], [1.0, 2, 3], [0, 2, 3],
                                      [-1, 2, 3], ["1", 2, 3]))
def test_resource_identity_rejects_malformed_shapes_and_types(protocol, identity):
    protocol["reject"](lambda: protocol["check_identity"](identity, identity), "resource-identity")


@pytest.mark.parametrize("expected", ([True, 2, 3], [1.0, 2, 3]))
def test_resource_identity_validates_expected_values_too(protocol, expected):
    protocol["reject"](lambda: protocol["check_identity"]([1, 2, 3], expected), "resource-identity")


@pytest.mark.parametrize("sequence, expected", ((True, 1), (False, 0), (1.0, 1),
                                               ("1", 1), (None, 1), (-1, -1),
                                               (1, True), (1, 1.0)))
def test_ack_sequence_rejects_numeric_coercion_and_negative_values(protocol, sequence, expected):
    record = {"seq": sequence, "cmd": "read", "ok": True, "snapshot": {}, "inventory": {}}
    protocol["reject"](lambda: protocol["check_ack"](record, expected, "read"), "peer-ack-order")


def test_strict_identity_and_ack_positive_controls(protocol):
    protocol["check_identity"]([1, 2, 3], [1, 2, 3])
    protocol["check_identity"]((1, 2, 3), (1, 2, 3))
    for sequence in (0, 1, 2):
        record = {"seq": sequence, "cmd": "read", "ok": True, "snapshot": {}, "inventory": {}}
        protocol["check_ack"](record, sequence, "read")

