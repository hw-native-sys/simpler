# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Public export recovery uses the same lease API as normal retirement."""

import json
import os
from unittest.mock import patch

import pytest
from simpler.buffer_export import BufferExportError
from simpler.task_interface import DataType

from .test_buffer_retirement import run_vmm_case


def export_controller(context):
    failure = json.loads(os.environ["SIMPLER_TEST_VMM_CASE"])["fault"]
    owner = context.create_worker()
    backing = owner.alloc_child_tensor(0, (512,), DataType.UINT8, exportable=True)
    first, second = owner.export_buffer(backing), owner.export_buffer(backing)
    assert first.token != second.token and min(first.token, second.token) >= 1 << 63
    owner.release_export(first)
    with pytest.raises(RuntimeError, match="external"):
        owner.free(backing)
    owner.release_export(second)
    lease = owner._vmm_lease
    operation = 2 if failure.startswith("release") else 1

    def lose_confirmation(worker, allocation, op, *args, **kwargs):
        if op == operation and failure.endswith("before"):
            raise TimeoutError("not sent")
        reply = lease(worker, allocation, op, *args, **kwargs)
        if op == operation:
            raise TimeoutError("reply received but confirmation unavailable")
        return reply

    exported = owner.export_buffer(backing) if operation == 2 else None
    with patch.object(owner, "_vmm_lease", side_effect=lose_confirmation):
        with pytest.raises(TimeoutError if exported else BufferExportError) as error:
            owner.release_export(exported) if exported else owner.export_buffer(backing)
        if exported is None:
            exported = error.value.exported
        with pytest.raises(TimeoutError):
            owner.release_export(exported)
        with pytest.raises(RuntimeError, match="external"):
            owner.free(backing)
        with pytest.raises(RuntimeError, match="external"):
            owner.close()

    with patch.object(owner, "_vmm_lease", wraps=lease) as reconcile:
        owner.release_export(exported)
    assert [call.args[2] for call in reconcile.call_args_list] == ([1, 2] if operation == 1 else [2])
    assert all(call.args[4] == exported.token for call in reconcile.call_args_list)
    owner.free(backing)


@pytest.mark.parametrize("failure", ["retain-before", "retain-after", "release-before", "release-after"])
def test_export_lease_lifetime_and_recovery(tmp_path, monkeypatch, failure):
    events = run_vmm_case(
        tmp_path,
        monkeypatch,
        controller="tests.ut.py.test_worker.test_buffer_export:export_controller",
        kind="export",
        fault=failure,
    )
    assert events == ["allocate", "retained", "retained", "released", "released", "retained", "released", "freed"]
