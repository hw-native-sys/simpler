# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The parent's reading of a chip child's device-teardown record.

The record exists because a single teardown error code cannot distinguish "no
reset ran", "the reset call failed" and "the reset call returned 0 but the
post-reset probe did not confirm". These cases pin the decode side of that: the
four real shapes, the commit-last rule that makes a killed child read as
unknown rather than as a partly populated success, and the validity identities
the producer is obliged to maintain.

They exercise the codec and the mailbox layout mirrors, not a live child: a
real teardown needs hardware, which these do not use.
"""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import pytest
from simpler.mpi_direct_cleanup import MpiDirectCleanupReport, _decode_cleanup_report
from simpler.task_interface import (
    TEARDOWN_REPORT_SCHEMA,
)
from simpler.teardown_report import (
    TeardownFlags,
    TeardownPath,
    TeardownReport,
    TeardownResetApi,
    TeardownResetStage,
    decode_teardown_report,
    encode_teardown_report_payload,
)

_WIRE = struct.Struct("=IiiBBBBiiiHHQ")
_PID = 4242

_API_RC_VALID = int(TeardownFlags.LAST_RESET_API_RC_VALID)
_SEQ_RC_VALID = int(TeardownFlags.RECOVERY_SEQUENCE_RC_VALID)
_PROBE_CONFIRMED = int(TeardownFlags.PROBE_CONFIRMED)


def _record(  # noqa: PLR0913 -- one keyword per wire field, so a case names exactly what it varies
    *,
    schema: int = TEARDOWN_REPORT_SCHEMA,
    child_pid: int = _PID,
    device_id: int = 3,
    path: int = int(TeardownPath.NORMAL),
    stage: int = int(TeardownResetStage.NOT_ATTEMPTED),
    api: int = int(TeardownResetApi.NONE),
    flags: int = 0,
    last_reset_api_rc: int = 0,
    recovery_sequence_rc: int = 0,
    teardown_rc: int = 0,
    invocations: int = 0,
    attempts: int = 0,
    reserved: int = 0,
) -> bytes:
    return _WIRE.pack(
        schema,
        child_pid,
        device_id,
        path,
        stage,
        api,
        flags,
        last_reset_api_rc,
        recovery_sequence_rc,
        teardown_rc,
        invocations,
        attempts,
        reserved,
    )


def _normal_reset_ok() -> bytes:
    """The rt-path reset returning 0, which no probe follows."""
    return _record(
        path=int(TeardownPath.NORMAL),
        stage=int(TeardownResetStage.API_OK_NO_PROBE),
        api=int(TeardownResetApi.RT_DEVICE_RESET),
        flags=_API_RC_VALID,
        last_reset_api_rc=0,
        invocations=1,
    )


# --------------------------------------------------------------------------
# The four real shapes
# --------------------------------------------------------------------------


def test_normal_reset_success_reports_no_probe_rather_than_confirmation():
    report = decode_teardown_report(_normal_reset_ok(), expected_pid=_PID)

    assert report.committed
    assert report.path is TeardownPath.NORMAL
    assert report.reset_stage is TeardownResetStage.API_OK_NO_PROBE
    assert report.reset_api is TeardownResetApi.RT_DEVICE_RESET
    assert report.last_reset_api_rc == 0
    assert report.reset_api_invoked
    # The distinction the stage exists for: a reset that returned 0 with
    # nothing checked afterwards is not a confirmed device generation.
    assert not report.probe_confirmed
    # No recovery wrapper ran, so its return is absent rather than a zero that
    # would read as a verdict nobody produced.
    assert report.recovery_sequence_rc is None
    assert report.recovery_attempts_total == 0


def test_early_return_reports_that_no_reset_api_ran():
    raw = _record(
        stage=int(TeardownResetStage.NOT_ATTEMPTED),
        api=int(TeardownResetApi.NONE),
        teardown_rc=-1001,
    )
    report = decode_teardown_report(raw, expected_pid=_PID)

    assert report.committed
    assert report.reset_stage is TeardownResetStage.NOT_ATTEMPTED
    assert report.reset_api is TeardownResetApi.NONE
    assert not report.reset_api_invoked
    # Absent, not zero: "no call" and "a call that returned 0" are different.
    assert report.last_reset_api_rc is None
    assert report.teardown_rc == -1001


def test_api_failure_then_preamble_failure_keeps_the_earlier_call():
    raw = _record(
        path=int(TeardownPath.FATAL),
        stage=int(TeardownResetStage.PREAMBLE_FAILED),
        api=int(TeardownResetApi.ACL_RESET_DEVICE_FORCE),
        flags=_API_RC_VALID | _SEQ_RC_VALID,
        last_reset_api_rc=507899,
        recovery_sequence_rc=-1001,
        teardown_rc=-1001,
        invocations=1,
        attempts=2,
    )
    report = decode_teardown_report(raw, expected_pid=_PID)

    assert report.committed
    # The stage is the last attempt's, which never reached a reset call...
    assert report.reset_stage is TeardownResetStage.PREAMBLE_FAILED
    # ...and the cumulative fields are what stop that from reading as "no reset
    # API ever ran in this teardown".
    assert report.reset_api_invocations_total == 1
    assert report.last_reset_api_rc == 507899
    assert report.recovery_attempts_total == 2
    assert report.recovery_sequence_rc == -1001


def test_reset_api_success_with_probe_failure_keeps_both_values():
    raw = _record(
        path=int(TeardownPath.FATAL),
        stage=int(TeardownResetStage.API_OK_PROBE_RUN),
        api=int(TeardownResetApi.ACL_RESET_DEVICE_FORCE),
        flags=_API_RC_VALID | _SEQ_RC_VALID,
        last_reset_api_rc=0,
        recovery_sequence_rc=507899,
        teardown_rc=507899,
        invocations=1,
        attempts=1,
    )
    report = decode_teardown_report(raw, expected_pid=_PID)

    assert report.committed
    assert report.last_reset_api_rc == 0
    assert report.recovery_sequence_rc == 507899
    assert not report.probe_confirmed


def test_confirmed_probe_is_the_only_probe_backed_value():
    raw = _record(
        path=int(TeardownPath.FATAL),
        stage=int(TeardownResetStage.API_OK_PROBE_RUN),
        api=int(TeardownResetApi.ACL_RESET_DEVICE_FORCE),
        flags=_API_RC_VALID | _SEQ_RC_VALID | _PROBE_CONFIRMED,
        invocations=1,
        attempts=1,
    )
    report = decode_teardown_report(raw, expected_pid=_PID)

    assert report.committed
    assert report.probe_confirmed
    assert report.recovery_sequence_rc == 0


# --------------------------------------------------------------------------
# Commit-last and generation
# --------------------------------------------------------------------------


def test_uncommitted_schema_reads_as_unknown():
    # A child killed before releasing the schema word leaves a payload behind.
    # It must never surface as a partly populated success.
    raw = _record(schema=0, stage=int(TeardownResetStage.API_OK_NO_PROBE), invocations=1, flags=_API_RC_VALID)
    report = decode_teardown_report(raw, expected_pid=_PID)

    assert report == TeardownReport()
    assert not report.committed


def test_unrecognised_schema_reads_as_unknown():
    raw = _record(schema=TEARDOWN_REPORT_SCHEMA + 1)
    assert not decode_teardown_report(raw, expected_pid=_PID).committed


def test_a_record_from_another_child_is_not_read_as_this_one():
    assert not decode_teardown_report(_normal_reset_ok(), expected_pid=_PID + 1).committed


def test_short_record_reads_as_unknown():
    assert not decode_teardown_report(_normal_reset_ok()[:-1], expected_pid=_PID).committed


def test_rank_stamps_its_pid_and_publishes_a_complete_record():
    payload = encode_teardown_report_payload(_normal_reset_ok(), child_pid=_PID + 1)
    assert decode_teardown_report(payload, expected_pid=_PID + 1).committed
    assert not decode_teardown_report(payload, expected_pid=_PID).committed


def test_encode_rejects_a_wrongly_sized_record():
    with pytest.raises(ValueError, match="teardown report must be"):
        encode_teardown_report_payload(b"\x00" * 8, child_pid=_PID)


# --------------------------------------------------------------------------
# Validity identities the producer owes
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        (
            "reserved bytes set",
            _record(reserved=1),
        ),
        (
            "reserved flag bit set",
            _record(flags=1 << 3),
        ),
        (
            "unknown path value",
            _record(path=9),
        ),
        (
            "unknown stage value",
            _record(stage=9),
        ),
        (
            "unknown reset api value",
            _record(api=9),
        ),
        (
            "api rc valid without an invocation",
            _record(flags=_API_RC_VALID, invocations=0),
        ),
        (
            "invocation without a valid api rc",
            _record(api=int(TeardownResetApi.RT_DEVICE_RESET), invocations=1),
        ),
        (
            "named api with no invocation",
            _record(api=int(TeardownResetApi.RT_DEVICE_RESET), flags=_API_RC_VALID, invocations=0),
        ),
        (
            "probe confirmed without the probe stage",
            _record(
                path=int(TeardownPath.FATAL),
                stage=int(TeardownResetStage.API_FAILED),
                api=int(TeardownResetApi.ACL_RESET_DEVICE_FORCE),
                flags=_API_RC_VALID | _SEQ_RC_VALID | _PROBE_CONFIRMED,
                invocations=1,
                attempts=1,
            ),
        ),
        (
            "probe confirmed with a non-zero recovery rc",
            _record(
                path=int(TeardownPath.FATAL),
                stage=int(TeardownResetStage.API_OK_PROBE_RUN),
                api=int(TeardownResetApi.ACL_RESET_DEVICE_FORCE),
                flags=_API_RC_VALID | _SEQ_RC_VALID | _PROBE_CONFIRMED,
                recovery_sequence_rc=7,
                invocations=1,
                attempts=1,
            ),
        ),
        (
            "recovery attempts on the normal path",
            _record(path=int(TeardownPath.NORMAL), attempts=1),
        ),
        (
            "ok stage with a non-zero api rc",
            _record(
                stage=int(TeardownResetStage.API_OK_NO_PROBE),
                api=int(TeardownResetApi.RT_DEVICE_RESET),
                flags=_API_RC_VALID,
                last_reset_api_rc=5,
                invocations=1,
            ),
        ),
    ],
)
def test_a_record_breaking_an_identity_reads_as_unknown(name, raw):
    # Not "partly usable": a producer this reader does not understand is a
    # reader that knows nothing, so the whole record is unknown.
    assert not decode_teardown_report(raw, expected_pid=_PID).committed, name


# --------------------------------------------------------------------------
# Mailbox layout mirrors
# --------------------------------------------------------------------------


def test_rank_cleanup_receipt_roundtrips_native_reset_observation():
    record = encode_teardown_report_payload(_normal_reset_ok(), child_pid=_PID)
    receipt = MpiDirectCleanupReport(
        "job", 123, 2, 0, "L2", 2, "observed", "succeeded", chip_teardown=(_PID, record.hex())
    )
    report = _decode_cleanup_report(receipt.to_dict()).device_teardown
    assert report is not None
    assert report.committed and report.child_pid == _PID and report.last_reset_api_rc == 0
    assert not report.probe_confirmed
    assert (
        _decode_cleanup_report({**receipt.to_dict(), "chip_teardown": [_PID, ""]}).device_teardown == TeardownReport()
    )
    assert _decode_cleanup_report({**receipt.to_dict(), "chip_teardown": None}).device_teardown is None
    with pytest.raises(ValueError, match="chip teardown"):
        _decode_cleanup_report({**receipt.to_dict(), "role": "SUB"})


# Which runtime publishes a report
# --------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parents[3]

# The onboard platform runner is shared, so the accessor is exported by every
# onboard module. What decides coverage is which module binds the capability
# strongly: only the approved runtime overrides the weak default.
_PUBLISHING_MODULE = ("a2a3", "host_build_graph")
_NON_PUBLISHING_MODULES = [
    ("a2a3", "tensormap_and_ringbuffer"),
    ("a5", "host_build_graph"),
    ("a5", "tensormap_and_ringbuffer"),
]


def _symbol_bindings(arch: str, runtime: str) -> dict[str, str]:
    library = _PROJECT_ROOT / "build" / "lib" / arch / "onboard" / runtime / "libhost_runtime.so"
    if not library.exists():
        pytest.skip(f"{arch}/onboard/{runtime} is not built in this tree")
    result = subprocess.run(["nm", "-D", "--defined-only", str(library)], check=True, capture_output=True, text=True)
    bindings = {}
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            bindings[parts[-1]] = parts[-2]
    return bindings


def test_only_the_approved_runtime_binds_the_teardown_capability_strongly():
    arch, runtime = _PUBLISHING_MODULE
    bindings = _symbol_bindings(arch, runtime)
    assert bindings.get("get_teardown_report") == "T"
    # "T" is the runtime's own override; "W" would be the weak default that
    # answers unsupported.
    assert bindings.get("teardown_report_supported_impl") == "T"


@pytest.mark.parametrize(("arch", "runtime"), _NON_PUBLISHING_MODULES)
def test_other_onboard_runtimes_keep_the_unsupported_default(arch, runtime):
    bindings = _symbol_bindings(arch, runtime)
    # The accessor exists because the platform TU is shared; what makes the
    # answer unsupported is that the capability is still the weak default.
    assert bindings.get("get_teardown_report") == "T"
    assert bindings.get("teardown_report_supported_impl") == "W"
