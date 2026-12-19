# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent checks for per-Core SRAM frames and SRAM-only Python interfaces."""

import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class Frame:
    """Byte offsets and sizes from the allocator, including its rounded reservation."""

    device: int
    core: int
    role: str
    offset: int
    nbytes: int
    reserved: int
    peak: int
    capacity: int

    def check(self, fields, required, *, alignment=64, granularity=128):
        """Compare frame-relative layout fields with independently required byte counts.

        Each mapping uses field names. The layout gives (offset, size), while required
        describes the active role's reads, writes and necessary ABI storage. Count a
        shared backing region once and check its aliases separately with check_view.
        """
        if alignment <= 0 or granularity <= 0 or self.offset < 0 or self.offset % granularity:
            raise ValueError(f"{self}: invalid alignment")
        if self.nbytes <= 0 or self.reserved != _align(self.nbytes, granularity):
            raise ValueError(f"{self}: invalid reservation")
        if not self.offset + self.reserved <= self.peak <= self.capacity:
            raise ValueError(f"{self}: invalid high water mark")
        extra = fields.keys() - required.keys()
        missing = required.keys() - fields.keys()
        if extra or missing:
            raise ValueError(f"{self}: unused={sorted(extra)}, missing={sorted(missing)}")
        cursor = 0
        for name, (offset, size) in sorted(fields.items(), key=lambda item: item[1][0]):
            if offset != _align(cursor, alignment) or (self.offset + offset) % alignment:
                raise ValueError(f"{self}: gap, overlap or misalignment at {name} offset {offset}")
            if size <= 0 or size != required[name]:
                raise ValueError(f"{self}: {name} reserves {size}, expected {required[name]}")
            cursor = offset + size
        if cursor != self.nbytes:
            raise ValueError(f"{self}: fields end at {cursor}, requested {self.nbytes}")

    def check_view(self, fields, name, offset, size, *, bases=()):
        """Check an actual address range and intermediate bases in Core coordinates."""
        relative, extent = fields[name]
        start = self.offset + relative
        if any(not self.offset <= base < self.offset + self.nbytes for base in bases):
            raise ValueError(f"{self}: intermediate base outside allocation for {name}")
        if size <= 0 or not start <= offset < offset + size <= start + extent:
            raise ValueError(f"{self}: {name} view outside field at {offset} size {size}")


def check_lifetimes(regions):
    """Check distinct backing regions on one Core from first write through last drain, inclusive."""
    active = []
    for name, offset, size, first, last in sorted(regions, key=lambda region: region[3]):
        if offset < 0 or size <= 0 or first > last:
            raise ValueError(f"invalid range or lifetime for {name}")
        active = [entry for entry in active if entry[3] >= first]
        for owner, start, end, drain in active:
            if start < offset + size and offset < end:
                raise ValueError(f"{name} overlaps {owner} at {first}, last reader drains at {drain}")
        active.append((name, offset, offset + size, last))


def _align(size, alignment):
    return (size + alignment - 1) // alignment * alignment


def gm_cursor_lines(source, *, scopes=None):
    """Find GM cursor references in a module or selected top-level SRAM-only scopes."""
    tree = ast.parse(source)
    roots: list[ast.AST] = [tree]
    if scopes is not None:
        roots = [node for node in tree.body if getattr(node, "name", None) in scopes]
        missing = set(scopes) - {getattr(node, "name") for node in roots}
        if missing or not roots:
            raise ValueError(f"missing SRAM scopes: {sorted(missing)}")
    names = {"global_offset", "next_global_offset", "gm_offset", "next_gm_offset", "gm_cursor", "global_cursor"}
    lines = set()
    for root in roots:
        for node in ast.walk(root):
            # Include keyword names, attributes, mapping keys, aliases and property definitions.
            for _, value in ast.iter_fields(node):
                if isinstance(value, str) and value in names:
                    lines.add(node.lineno)
    return sorted(lines)
