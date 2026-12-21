# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A5 Calendar runtime with the PerCounter task-claim implementation."""

import hashlib
import os
from pathlib import Path
from runpy import run_path

ARCH_EXCLUSIVE = True
BUILD_BY_DEFAULT = os.getenv("SIMPLER_BUILD_PERCOUNTER") == "1"


def _build_config():
    private = Path(__file__).resolve().parent
    shared = private.with_name("host_build_graph")
    root = private.parents[3]
    # Quoted includes in a shared .cpp or .h start in its own directory.
    # Present a single source tree so every compiler picks the private override.
    sources = {}
    for directory in (shared, private):
        for path in directory.rglob("*"):
            if path.suffix in {".cpp", ".h"}:
                sources[path.relative_to(directory)] = path
    manifest = "\n".join(str(sources[key].relative_to(root)) for key in sorted(sources))
    version = hashlib.sha256(manifest.encode()).hexdigest()[:16]
    tree = root / "build" / "cache" / "percounter-sources" / version
    for relative, source in sources.items():
        link = tree / relative
        if not link.is_symlink():
            link.parent.mkdir(parents=True, exist_ok=True)
            try:
                link.symlink_to(os.path.relpath(source, link.parent))
            except FileExistsError:
                if link.resolve() != source:
                    raise

    config = run_path(str(shared / "build_config.py"))["BUILD_CONFIG"]
    for target, fields in config.items():
        for key, paths in fields.items():
            remapped = []
            for path in paths:
                original = (shared / path).resolve()
                resolved = tree / original.relative_to(shared) if original.is_relative_to(shared) else original
                remapped.append(str(resolved))
            fields[key] = remapped
        if target in ("aicore", "aicpu"):
            fields["include_dirs"].append(str(root / "build" / "pto-isa" / "include"))
    return config


def __getattr__(name):
    # Runtime discovery reads only BUILD_BY_DEFAULT, including on read-only installs.
    if name == "BUILD_CONFIG":
        return _build_config()
    raise AttributeError(name)
