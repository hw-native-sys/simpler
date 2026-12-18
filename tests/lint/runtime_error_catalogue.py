# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate the runtime error registry. Run with --write to refresh derived files."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATUS = ROOT / "src/common/runtime_status"
REGISTRY = STATUS / "catalogue.json"
GUIDE = ROOT / "docs/troubleshooting/device-error-codes.md"
BEGIN = "<!-- BEGIN GENERATED RUNTIME ERRORS -->"
END = "<!-- END GENERATED RUNTIME ERRORS -->"
QUEUE_NAMES = {"READY_QUEUE_BUDGET", "READY_QUEUE_OVERFLOW"}
# These public kernel names also back KernelErrorCode in platform-neutral code.
KERNEL_NAMES = {"KERNEL_INVALID_OUTPUT", "KERNEL_INDEX_OUT_OF_RANGE", "KERNEL_NON_FINITE_VALUE"}


def validate(data, previous=None):
    objects = data["objects"]
    for prefix, label in objects.items():
        if not re.fullmatch(r"[1-5][0-9]{3}", prefix) or prefix.endswith("00") or not label.strip():
            raise ValueError(f"invalid or reserved runtime object {prefix}")
    codes = {}
    names = set()
    shorts = {}
    for row in data["errors"]:
        code, name, short = row["code"], row["name"], row["short"]
        if type(code) is not int or str(code // 100) not in objects or code % 100 == 0 or code in codes:
            raise ValueError(f"unknown object, invalid or duplicate error code {code}")
        if not re.fullmatch("[A-Z][A-Z0-9_]*", name) or name in names or name == "NONE":
            raise ValueError(f"invalid or duplicate name {name}")
        if short is not None:
            if type(short) is not int or not 0 < short <= 999 or short == 6:
                raise ValueError(f"invalid or retired short code {short}")
            if (short == 104 and name not in QUEUE_NAMES) or (short != 104 and short in shorts):
                raise ValueError(f"ambiguous short code {short}")
            shorts.setdefault(short, set()).add(name)
        if not all(row[key].strip() for key in ("description", "hint", "area")):
            raise ValueError(f"missing diagnostic for {name}")
        codes[code] = (name, short)
        names.add(name)
    legacy = data["legacy_queue"]
    if shorts.get(104) != QUEUE_NAMES or legacy["name"] != "READY_QUEUE_OVERFLOW":
        raise ValueError("short code 104 must retain the combined ready queue diagnosis")
    if not legacy["description"].strip() or not legacy["hint"].strip():
        raise ValueError("missing diagnostic for short code 104")
    if previous:
        check_compatibility(previous, codes, objects)


def check_compatibility(previous, codes, objects):
    for old in previous["errors"]:
        if codes.get(old["code"]) != (old["name"], old["short"]):
            raise ValueError(f"changed or removed published error {old['name']}")
    for prefix, label in previous["objects"].items():
        if objects.get(prefix) != label:
            raise ValueError(f"changed or removed published object {prefix}")


def outputs(data):
    license_text = (STATUS / "error_codes.h").read_text(encoding="utf-8").split("#pragma once")[0]
    banner = license_text + "// Generated from catalogue.json by tests/lint/runtime_error_catalogue.py.\n"
    header = banner + "#pragma once\n\n"
    classified, short, values, entries = [], [], [], []
    index = [
        BEGIN,
        "",
        "| A2/A3 | Short | Object | Name | First place to check |",
        "| ----- | ----- | ------ | ---- | -------------------- |",
    ]
    for row in sorted(data["errors"], key=lambda item: item["code"]):
        code, name, old = row["code"], row["name"], row["short"]
        symbol = ("SIMPLER_A2A3_TMR_" if name in KERNEL_NAMES else "SIMPLER_ERROR_") + name
        classified.append(f"#define {symbol} {code}")
        alias = "0"
        if old is not None:
            short_name = "SIMPLER_SHORT_" + (data["legacy_queue"]["name"] if old == 104 else name)
            short.append(f"#define {symbol} {short_name}")
            if name != "READY_QUEUE_BUDGET":
                values.append(f"#define {short_name} {old}")
            if old != 104:
                alias = short_name
        # The short build has a single queue entry. Kernel diagnostics are TMR-only.
        if old == 104:
            entries.append("#if SIMPLER_ERROR_READY_QUEUE_BUDGET != SIMPLER_ERROR_READY_QUEUE_OVERFLOW")
        elif name in KERNEL_NAMES or old is None:
            entries.append(f"#ifdef SIMPLER_ERROR_{name}")
        entries.append(entry(row, "SIMPLER_ERROR_" + name, alias))
        if old in (104, None) or name in KERNEL_NAMES:
            entries.append("#endif")
        obj = data["objects"][str(code // 100)]
        index.append(f"| {code} | {old or '—'} | {obj} | {name} | {row['area']} |")
    index.extend(["", END])
    text = GUIDE.read_text(encoding="utf-8")
    before, section = text.split(BEGIN)
    _, after = section.split(END)
    return {
        STATUS / "classified/runtime_error_codes.h": header + "\n".join(classified) + "\n",
        STATUS / "short/runtime_error_codes.h": header
        + '#include "../short_error_values.h"\n\n'
        + "\n".join(short)
        + "\n",
        STATUS / "short_error_values.h": header + "\n".join(values) + "\n",
        STATUS / "error_entries.inc": banner
        + "\n".join(entries)
        + "\n"
        + entry(data["legacy_queue"], "SIMPLER_SHORT_READY_QUEUE_OVERFLOW", "0")
        + "\n",
        GUIDE: before + "\n".join(index) + after,
    }


def entry(row, symbol, alias):
    fields = [symbol, alias, *(json.dumps(row[key]) for key in ("name", "description", "hint"))]
    return "{" + ", ".join(fields[:3]) + ",\n    " + ",\n    ".join(fields[3:]) + "},"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    base = os.environ.get("BASE_SHA") or "HEAD"
    path = REGISTRY.relative_to(ROOT).as_posix()
    previous = None
    if subprocess.check_output(["git", "ls-tree", base, "--", path], cwd=ROOT):
        previous = json.loads(subprocess.check_output(["git", "show", f"{base}:{path}"], cwd=ROOT))
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    validate(data, previous)
    for target, content in outputs(data).items():
        if args.write:
            target.write_text(content, encoding="utf-8")
        elif not target.is_file() or target.read_text(encoding="utf-8") != content:
            raise SystemExit(f"Stale {target.name}. Run python tests/lint/runtime_error_catalogue.py --write")


if __name__ == "__main__":
    main()
