# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reject idle cursors, hidden reservations and unsafe frame reuse."""

from dataclasses import replace

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.resource_audit import (
    Frame,
    check_lifetimes,
    gm_cursor_lines,
)

FRAME = Frame(device=3, core=11, role="reduce", offset=256, nbytes=144, reserved=256, peak=512, capacity=1024)
FIELDS = {"scratch": (0, 52), "out": (64, 64), "directory": (128, 16)}
NEEDED = {"scratch": 52, "out": 64, "directory": 16}


def test_role_reservation():
    FRAME.check(FIELDS, NEEDED)
    FRAME.check_view(FIELDS, "out", 352, 32, bases=(256, 320))
    FRAME.check_view(FIELDS, "directory", 384, 16)
    for name in ("weights", "resident_staging"):
        with pytest.raises(ValueError, match=f"unused=.*{name}"):
            FRAME.check({**FIELDS, name: (192, 64)}, NEEDED)
    with pytest.raises(ValueError, match="missing=.*directory"):
        FRAME.check({k: v for k, v in FIELDS.items() if k != "directory"}, NEEDED)


@pytest.mark.parametrize("offset", [0, 63, 128])
def test_bad_field_offset(offset):
    with pytest.raises(ValueError, match="at out"):
        FRAME.check(dict(FIELDS, out=(offset, 64)), NEEDED)


@pytest.mark.parametrize("change", [dict(capacity=511), dict(peak=511), dict(reserved=384), dict(nbytes=208)])
def test_hidden_tail_or_overflow(change):
    with pytest.raises(ValueError, match="core=11"):
        replace(FRAME, **change).check(FIELDS, NEEDED)


def test_bad_alias_or_intermediate_pointer():
    with pytest.raises(ValueError, match="outside field"):
        FRAME.check_view(FIELDS, "out", 352, 33)
    for base in (255, 400):
        with pytest.raises(ValueError, match="intermediate"):
            FRAME.check_view(FIELDS, "out", 320, 64, bases=(base,))


def test_reuse_after_indirect_reader():
    readers = [("partial", 128, 64, 1, 6), ("output", 192, 64, 2, 9)]
    check_lifetimes([*readers, ("next", 128, 64, 7, 10)])
    with pytest.raises(ValueError, match="overlaps partial"):
        check_lifetimes([("next", 128, 64, 6, 10), *readers])


def test_sram_scope_and_live_mixed_memory():
    source = """def prepare(global_offset):
    cursor = aligned(global_offset)
    return dict(next_global_offset=cursor)
def caller(binding):
    prepare(global_offset=binding.next_global_offset)
    return binding["next_global_offset"]
class Binding:
    @property
    def next_global_offset(self):
        return self.cursor
def combine(global_offset):
    return transfer(global_offset=global_offset)
def local():
    return allocate_sram()
"""
    assert gm_cursor_lines(source, scopes={"prepare", "caller", "Binding", "local"}) == [1, 2, 3, 5, 6, 9]
    assert gm_cursor_lines(source, scopes={"local"}) == []
    assert gm_cursor_lines(source)[-2:] == [11, 12]
    with pytest.raises(ValueError, match="missing SRAM scopes"):
        gm_cursor_lines(source, scopes={"typo"})
