# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Locate Ascend diagnostics by recording and device execution sequence."""

from __future__ import annotations

import json
import re
from pathlib import Path

_RECORDING = re.compile(r"recording_(0|[1-9][0-9]*)")
_EXECUTION = re.compile(r"execution_([1-9][0-9]*)")


def execution_prefix(directory: Path) -> Path | None:
    """Return the call prefix for a recording_N/execution_M directory."""
    if _EXECUTION.fullmatch(directory.name) and _RECORDING.fullmatch(directory.parent.name):
        return directory.parent.parent
    return None


def _numbered_directories(root: Path, glob: str, pattern: re.Pattern) -> list[Path]:
    numbered = []
    for directory in root.glob(glob):
        number = pattern.fullmatch(directory.name)
        if number and directory.is_dir():
            numbered.append((int(number[1]), directory))
    return [directory for _, directory in sorted(numbered)]


def recording_directories(prefix: Path | str) -> list[Path]:
    """List recordings numerically, including Host preparations without replay."""
    return _numbered_directories(Path(prefix), "recording_*", _RECORDING)


def execution_directories(prefix: Path | str) -> list[Path]:
    """List executions numerically under a call prefix or an explicit execution."""
    root = Path(prefix)
    if execution_prefix(root) is not None:
        return [root] if root.is_dir() else []
    return [
        execution
        for recording in recording_directories(root)
        for execution in _numbered_directories(recording, "execution_*", _EXECUTION)
    ]


def single_execution_directory(prefix: Path | str) -> Path:
    """Resolve one execution without guessing between recordings or replays."""
    executions = execution_directories(prefix)
    if not executions:
        raise FileNotFoundError(f"No DFX execution found under {prefix}")
    if len(executions) != 1:
        raise ValueError(f"Found {len(executions)} DFX executions under {prefix}, specify an execution directory")
    return executions[0]


def read_args_dump_manifest(manifest_path: Path) -> dict:
    """Validate execution-scoped Args Dump metadata while allowing direct dumps."""
    manifest = json.loads(manifest_path.read_text())
    execution = manifest_path.absolute().parent.parent
    if execution_prefix(execution) is not None:
        sequence = manifest.get("execution_sequence")
        if not isinstance(sequence, int) or execution.name != f"execution_{sequence}":
            raise ValueError(f"Args Dump sequence does not match {execution}")
        if manifest.get("bin_file") not in (None, "args.bin"):
            raise ValueError(f"Unexpected Args Dump payload name in {manifest_path}")
    return manifest
