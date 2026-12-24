# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Only an issued copy can poison a Worker-owned payload."""

import pytest
from simpler import comm_region

from test_worker.test_worker_chip_orch_comm import _owned_region_sim_worker, _sim_runtime_or_skip


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_invalid_payload_arguments_preserve_region_for_next_run(platform):
    _sim_runtime_or_skip(platform)
    worker = _owned_region_sim_worker(platform)
    try:
        worker.init()
        region = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        descriptor = region.descriptor_scalars()
        observed = []

        def orch(_orch, _args, _cfg):
            observed.append(region.descriptor_scalars())

        root = worker.register(orch, kind="orch")
        worker.run(root)
        with worker._worker_chip_region_host_access():
            with pytest.raises(ValueError, match="exceeds host buffer"):
                region.payload_write(0, bytearray(1), 2)
            with pytest.raises(ValueError, match="exceeds part size"):
                region.payload_write(63, b"ab")
            with pytest.raises(ValueError, match="exceeds host buffer"):
                region.payload_read(0, bytearray(1), 2)
            with pytest.raises(ValueError, match="must be writable"):
                region.payload_read(0, b"ab")
            assert region._instance.data_plane_error is None
            region.payload_write(0, b"ok")
            result = bytearray(2)
            region.payload_read(0, result)
            assert result == b"ok"
        worker.run(root)
        assert observed == [descriptor, descriptor]
    finally:
        worker.close()


@pytest.mark.parametrize("operation", ["write", "read"])
def test_issued_payload_copy_error_poisons_region(monkeypatch, operation):
    _sim_runtime_or_skip("a2a3sim")
    worker = _owned_region_sim_worker("a2a3sim")
    try:
        worker.init()
        region = worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)
        binding = "_host_vmm_copy_to" if operation == "write" else "_host_vmm_copy_from"
        copy = getattr(comm_region, binding)
        error = ValueError("copy failed after issue")

        def issue_then_fail(*args):
            copy(*args)
            raise error

        monkeypatch.setattr(comm_region, binding, issue_then_fail)
        with worker._worker_chip_region_host_access():
            transfer = region.payload_write if operation == "write" else region.payload_read
            with pytest.raises(ValueError, match="copy failed after issue"):
                transfer(0, bytearray(2))
            assert region._instance.data_plane_error is error
            with pytest.raises(RuntimeError, match="poisoned"):
                region.descriptor_scalars()
            with pytest.raises(RuntimeError, match="poisoned"):
                transfer(0, bytearray(2))
    finally:
        worker.close()
