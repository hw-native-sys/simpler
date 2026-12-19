# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Contract and compatibility checks for the generated runtime catalogue."""

import json
from copy import deepcopy

import pytest

from tests.lint import runtime_error_catalogue as catalogue


@pytest.fixture
def registry():
    data = json.loads(catalogue.REGISTRY.read_text(encoding="utf-8"))
    # Isolate these checks from future allocations and changes to the row order.
    data["errors"] = sorted(
        (row for row in data["errors"] if row["code"] in {100102, 100201, 200101}),
        key=lambda row: row["code"],
    )
    return data


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("code", 900101),
        ("code", 999999),
        ("code", 600101),
        ("code", 200101),
        ("code", 100100),
        ("name", "READY_QUEUE_OVERFLOW"),
        ("short", 104),
        ("short", 6),
        ("hint", " "),
    ],
)
def test_invalid_entry_is_rejected(registry, field, value):
    registry["errors"][0][field] = value
    with pytest.raises(ValueError):
        catalogue.validate(registry)


@pytest.mark.parametrize("prefix", ["1000", "6001", "9001", "9901"])
def test_reserved_objects_are_rejected(registry, prefix):
    registry["objects"][prefix] = "Reserved"
    with pytest.raises(ValueError, match="reserved"):
        catalogue.validate(registry)


def test_published_meanings_survive_new_allocations(registry):
    previous = deepcopy(registry)
    entry = dict(registry["errors"][0], name="NEW_CONDITION", code=100103, short=None)
    registry["errors"].append(entry)
    catalogue.validate(registry, previous)
    registry["errors"].pop(0)
    with pytest.raises(ValueError, match="published"):
        catalogue.validate(registry, previous)


def test_checked_in_tables_match_registry():
    registry = json.loads(catalogue.REGISTRY.read_text(encoding="utf-8"))
    catalogue.validate(registry)
    for path, content in catalogue.outputs(registry).items():
        assert path.read_text(encoding="utf-8") == content
