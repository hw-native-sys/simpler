#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Print one premise-scan line from an attempt log.

The resource id is read from the premise-record line in the log. Debt text is
matched only as a full "provider resource <id>: ..." clause. Other resource
ids are listed and do not change this id's verdict. Non-provider teardown text
is reported as see-traceback without classifying it.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

_TOKEN = r"[A-Z][A-Z0-9_]*"
_TRIPLE = rf"{_TOKEN} {_TOKEN} {_TOKEN}"
_FORM_A_DETAIL = rf"{_TRIPLE}(?:, {_TRIPLE})*"
_DEBT_RE = re.compile(
    rf"provider resource (?P<rid>\d+): (?P<detail>CLEANUP_INCOMPLETE|{_FORM_A_DETAIL})(?=\s|$|[,;\)])"
)
_RECORD_ID_RE = re.compile(r"(?:^|\s)provider_resource_id=(\d+)(?:\s|$)")
_UNPREFIXED_SENTENCE = "CLEANUP_INCOMPLETE requires structured per-part failures"
_TEARDOWN_MARKER = "chip process resource teardown failed:"

_SCAN_FIELDS = (
    "log",
    "resource_id",
    "provider_debt_form",
    "provider_debt",
    "cleanup_incomplete_unprefixed",
    "op_values",
    "other_resource_ids_seen",
    "teardown_other",
    "verdict",
)


def _field_token(value: str) -> str:
    text = "_".join(str(value).split())
    if not text:
        return "n/a"
    return text


@dataclass
class ScanResult:
    log: str
    resource_id: str
    provider_debt_form: str
    provider_debt: str
    cleanup_incomplete_unprefixed: str
    op_values: str
    other_resource_ids_seen: str
    teardown_other: str
    verdict: str

    def render(self) -> str:
        parts = ["premise-scan"]
        for name in _SCAN_FIELDS:
            parts.append(f"{name}={_field_token(getattr(self, name))}")
        return " ".join(parts)


def logged_resource_id(text: str) -> str | None:
    """Resource id from the first premise-record line, if that line has one."""
    for line in text.splitlines():
        stripped = line.lstrip()
        if not stripped.startswith("premise-record"):
            continue
        match = _RECORD_ID_RE.search(stripped)
        if match is not None:
            return match.group(1)
    return None


def _split_triples(detail: str) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    for piece in detail.split(", "):
        part, op_name, cause = piece.split(" ")
        rows.append((part, op_name, cause))
    return rows


def _teardown_other(text: str) -> str:
    residue = False
    for line in text.splitlines():
        index = line.find(_TEARDOWN_MARKER)
        if index < 0:
            continue
        tail = line[index + len(_TEARDOWN_MARKER) :]
        tail = _DEBT_RE.sub(" ", tail)
        tail = tail.replace(_UNPREFIXED_SENTENCE, " ")
        tail = re.sub(r"[\s;:,.]+", "", tail)
        if tail:
            residue = True
    if residue:
        return "see-traceback"
    return "none"


def _collect_debts(text: str, resource_id: str) -> tuple[bool, list[str], list[str]]:
    form_b = False
    details: list[str] = []
    other_ids: list[str] = []
    seen_details: set[str] = set()
    seen_other: set[str] = set()
    for match in _DEBT_RE.finditer(text):
        rid = match.group("rid")
        detail = match.group("detail")
        if rid != resource_id:
            if rid not in seen_other:
                seen_other.add(rid)
                other_ids.append(rid)
            continue
        if detail in seen_details:
            continue
        seen_details.add(detail)
        if detail == "CLEANUP_INCOMPLETE":
            form_b = True
        else:
            details.append(detail)
    return form_b, details, other_ids


def scan_text(text: str, log_name: str, resource_id: str) -> ScanResult:
    form_b, details, other_ids = _collect_debts(text, resource_id)
    debt_parts: list[str] = []
    op_values: list[str] = []
    for detail in details:
        for part, op_name, cause in _split_triples(detail):
            debt_parts.append(f"{part}:{op_name}:{cause}")
            op_values.append(op_name)
    unprefixed = _UNPREFIXED_SENTENCE in text
    if form_b:
        provider_debt_form = "form-b"
        provider_debt = "CLEANUP_INCOMPLETE"
    elif debt_parts:
        provider_debt_form = "form-a"
        provider_debt = ",".join(debt_parts)
    else:
        provider_debt_form = "none"
        provider_debt = "none"
    if form_b or unprefixed:
        verdict = "fallback"
    elif debt_parts:
        verdict = "form-a"
    else:
        verdict = "no-debt-string"
    return ScanResult(
        log=log_name,
        resource_id=resource_id,
        provider_debt_form=provider_debt_form,
        provider_debt=provider_debt,
        cleanup_incomplete_unprefixed="yes" if unprefixed else "no",
        op_values=",".join(op_values) if op_values else "n/a",
        other_resource_ids_seen=",".join(other_ids) if other_ids else "none",
        teardown_other=_teardown_other(text),
        verdict=verdict,
    )


def format_scan_line(text: str, log_name: str, resource_id: str) -> str:
    return scan_text(text, log_name, resource_id).render()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print one premise-scan line for an attempt log.")
    parser.add_argument("--log", required=True)
    parser.add_argument("--resource-id", default=None)
    args = parser.parse_args(argv)
    try:
        text = Path(args.log).read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        print(f"premise-scan-error log={args.log} error={type(exc).__name__}", file=sys.stderr)
        return 2
    logged = logged_resource_id(text)
    if logged is None:
        print(f"premise-scan-error log={args.log} error=missing-provider-resource-id", file=sys.stderr)
        return 2
    if args.resource_id is not None and str(args.resource_id) != logged:
        print(
            f"premise-scan-note ignored-resource-id={args.resource_id} using-log-resource-id={logged}",
            file=sys.stderr,
        )
    print(format_scan_line(text, args.log, logged), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
