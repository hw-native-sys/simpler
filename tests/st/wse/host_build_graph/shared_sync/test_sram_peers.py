# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Single-Device bounded SRAM views, overlap checks, and preflight validation."""

from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dma.test_dma_lifetime import upload
from tests.st.wse.host_build_graph.dsv41.common.communication import tensor_transfer
from tests.st.wse.host_build_graph.shared_gm.test_gm_grants import read

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def allocate(worker, core, size):
    return worker.device_memory().alloc_local([core], shape=(size,), dtype=DataType.UINT8)[0]


def view(binding, core, address, size):
    return binding.view(address.tensor((size,), DataType.UINT8), child=0, core=core, address=address)


@pytest.fixture
def worker(st_device_ids, st_platform):
    with Worker(
        WorkerSpec(2, device_id=st_device_ids[0]),
        platform=st_platform,
        runtime="host_build_graph",
    ) as instance:
        instance.init()
        yield instance


def test_preflight_and_failure_with_adjacent_inputs(worker):
    frame = allocate(worker, 2, 64)
    upload(worker, frame, np.full(64, 0xA5, dtype=np.uint8))

    def prepare(binding, overlap=False):
        with binding:
            source = view(binding, 2, frame, 8)
            binding.input(source, data=b"abcdefgh")
            binding.input(view(binding, 2, frame + 8, 40), data=bytes(range(40)))
            binding.input(view(binding, 2, frame + (47 if overlap else 48), 16), data=0)

    copy_to = worker.copy_to

    def fail_table(dst, src, **kwargs):
        if dst.base == frame.base + 8:
            raise OSError("table H2D failure")
        copy_to(dst, src, **kwargs)

    with patch.object(worker, "submit", wraps=worker.submit) as submits:
        with pytest.raises(ValueError, match="overlap"):
            prepare(SramBinding(worker), overlap=True)
        assert read(worker, frame, 64) == b"\xa5" * 64
        failed = SramBinding(worker)
        with patch.object(worker, "copy_to", fail_table), pytest.raises(OSError, match="table H2D failure"):
            prepare(failed)
        submits.assert_not_called()
    assert read(worker, frame, 64) == b"abcdefgh" + b"\xa5" * 56
    retry = SramBinding(worker)
    prepare(retry)
    assert read(worker, frame, 64) == b"abcdefgh" + bytes(range(40)) + bytes(16)
    retry.close()


def test_invalid_source_core_and_target_extent(worker, st_device_ids):
    address = allocate(worker, 2, 64)
    target = allocate(worker, 6, 64)
    with pytest.raises(ValueError, match="Core"), SramBinding(worker) as binding:
        view(binding, 3, address, 64)
    source = tensor_transfer.Endpoint(address, 64, 0, 2, st_device_ids[0])
    destination = tensor_transfer.Endpoint(target, 64, 0, 6, st_device_ids[0])
    with pytest.raises(ValueError):
        destination.slice(1, 64)
    with pytest.raises(ValueError):
        tensor_transfer.Edge(source, destination.slice(0, 63))
    with pytest.raises(ValueError):
        tensor_transfer.reject_source_destination_overlaps([(source, 0, 40)], [(source, 39, 8)])


@pytest.mark.device_count(2)
def test_source_from_another_worker(st_device_ids, st_platform):
    def instance(device):
        return Worker(WorkerSpec(2, device_id=device), platform=st_platform, runtime="host_build_graph")

    with instance(st_device_ids[0]) as worker, instance(st_device_ids[1]) as other:
        worker.init()
        other.init()
        with SramBinding(other) as foreign, SramBinding(worker) as binding:
            source = view(foreign, 2, allocate(other, 2, 64), 64)
            with pytest.raises(ValueError, match="different binding"):
                binding.indirect_input(source)
        binding.close()
        foreign.close()


def test_binding_invalidated_on_source_reallocation(worker):
    source = allocate(worker, 2, 512)
    with SramBinding(worker) as binding:
        member = view(binding, 2, source, 512)
        binding.input(member, data=bytes([17]) * 512)
        binding.indirect_input(member)
    base, identity = source.base, source.identity
    worker.device_memory().free_local([source])
    replacement = allocate(worker, 2, 512)
    assert replacement.base == base and replacement.identity != identity
    with pytest.raises(ValueError, match="live|released|closed|revoked"):
        binding._validate()
    binding.close()
