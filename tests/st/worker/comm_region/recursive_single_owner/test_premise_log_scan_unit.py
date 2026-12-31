#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Pure-text checks for the attempt-log scanner.

Each case is an inline log. The assertions cover the premise-scan fields only.
"""

from __future__ import annotations

import pytest

from tests.st.worker.comm_region.recursive_single_owner._premise_log_scan import _SCAN_FIELDS, format_scan_line, main

pytestmark = pytest.mark.manual

_SCAN_KEYS = _SCAN_FIELDS


def _record(resource_id: int = 1) -> str:
    return (
        "premise-record platform=a2a3sim mechanism=R chip_pid=10 state_first=Z"
        f" provider_resource_id={resource_id} verdict=hold"
    )


def _log(*bodies: str, resource_id: int = 1) -> str:
    return "\n".join((*bodies, _record(resource_id), ""))


def _fields(line: str) -> dict[str, str]:
    assert line.startswith("premise-scan ")
    parts = line.split()
    assert [part.split("=", 1)[0] for part in parts[1:]] == list(_SCAN_KEYS)
    return dict(part.split("=", 1) for part in parts[1:])


def test_form_a_single_part_debt():
    text = _log(
        "RuntimeError: chip process resource teardown failed: provider resource 1: PAYLOAD RELEASE BACKEND_ERROR"
    )
    fields = _fields(format_scan_line(text, "attempt.log", "1"))
    assert fields["provider_debt_form"] == "form-a"
    assert fields["provider_debt"] == "PAYLOAD:RELEASE:BACKEND_ERROR"
    assert fields["cleanup_incomplete_unprefixed"] == "no"
    assert fields["op_values"] == "RELEASE"
    assert fields["other_resource_ids_seen"] == "none"
    assert fields["teardown_other"] == "none"
    assert fields["verdict"] == "form-a"
    assert fields["resource_id"] == "1"


def test_form_a_two_part_debt():
    text = _log(
        "RuntimeError: chip process resource teardown failed:"
        " provider resource 1: PAYLOAD RELEASE BACKEND_ERROR, COUNTER RELEASE INTERRUPTED"
    )
    fields = _fields(format_scan_line(text, "attempt.log", "1"))
    assert fields["provider_debt_form"] == "form-a"
    assert fields["provider_debt"] == "PAYLOAD:RELEASE:BACKEND_ERROR,COUNTER:RELEASE:INTERRUPTED"
    assert fields["op_values"] == "RELEASE,RELEASE"
    assert fields["cleanup_incomplete_unprefixed"] == "no"
    assert fields["verdict"] == "form-a"
    assert fields["teardown_other"] == "none"


def test_form_b_cleanup_incomplete_is_fallback():
    text = _log("RuntimeError: chip process resource teardown failed: provider resource 1: CLEANUP_INCOMPLETE")
    fields = _fields(format_scan_line(text, "attempt.log", "1"))
    assert fields["provider_debt_form"] == "form-b"
    assert fields["provider_debt"] == "CLEANUP_INCOMPLETE"
    assert fields["cleanup_incomplete_unprefixed"] == "no"
    assert fields["op_values"] == "n/a"
    assert fields["verdict"] == "fallback"
    assert fields["teardown_other"] == "none"


def test_unprefixed_cleanup_incomplete_text_is_fallback():
    text = _log(
        "ValueError: CLEANUP_INCOMPLETE requires structured per-part failures",
        "note BACKEND_ERROR RELEASE provider resource without an id",
    )
    fields = _fields(format_scan_line(text, "attempt.log", "1"))
    assert fields["provider_debt_form"] == "none"
    assert fields["provider_debt"] == "none"
    assert fields["cleanup_incomplete_unprefixed"] == "yes"
    assert fields["op_values"] == "n/a"
    assert fields["other_resource_ids_seen"] == "none"
    assert fields["verdict"] == "fallback"


def test_other_resource_id_does_not_change_verdict():
    text = _log(
        "provider resource 1: PAYLOAD RELEASE BACKEND_ERROR",
        "provider resource 44: CLEANUP_INCOMPLETE",
    )
    fields = _fields(format_scan_line(text, "attempt.log", "1"))
    assert fields["verdict"] == "form-a"
    assert fields["provider_debt_form"] == "form-a"
    assert fields["provider_debt"] == "PAYLOAD:RELEASE:BACKEND_ERROR"
    assert fields["cleanup_incomplete_unprefixed"] == "no"
    assert fields["other_resource_ids_seen"] == "44"


def test_non_release_operation_is_recorded():
    text = _log("provider resource 1: PAYLOAD MATERIALIZE BACKEND_ERROR")
    fields = _fields(format_scan_line(text, "attempt.log", "1"))
    assert fields["provider_debt_form"] == "form-a"
    assert fields["provider_debt"] == "PAYLOAD:MATERIALIZE:BACKEND_ERROR"
    assert fields["op_values"] == "MATERIALIZE"
    assert fields["verdict"] == "form-a"


def test_log_without_debt_string():
    text = _log(
        "attempt finished",
        "saw BACKEND_ERROR and RELEASE and provider resource in a note",
        "RuntimeError: chip process resource teardown failed: domain cleanup failed: domain 2: boom",
    )
    fields = _fields(format_scan_line(text, "attempt.log", "1"))
    assert fields["provider_debt_form"] == "none"
    assert fields["provider_debt"] == "none"
    assert fields["cleanup_incomplete_unprefixed"] == "no"
    assert fields["op_values"] == "n/a"
    assert fields["other_resource_ids_seen"] == "none"
    assert fields["teardown_other"] == "see-traceback"
    assert fields["verdict"] == "no-debt-string"


def test_resource_id_is_taken_from_the_log(tmp_path, capsys):
    path = tmp_path / "attempt.log"
    path.write_text(_log("provider resource 1: PAYLOAD RELEASE BACKEND_ERROR"), encoding="utf-8")
    exit_code = main(["--log", str(path), "--resource-id", "99"])
    captured = capsys.readouterr()
    assert exit_code == 0
    fields = _fields(captured.out.strip())
    assert fields["resource_id"] == "1"
    assert fields["verdict"] == "form-a"
    assert "ignored-resource-id=99" in captured.err
    assert "using-log-resource-id=1" in captured.err
