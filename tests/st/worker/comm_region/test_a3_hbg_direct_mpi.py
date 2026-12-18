# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from contextlib import ExitStack
from struct import Struct

import pytest
from simpler import WorkerSpec
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from tests.st.worker.comm_region._hbg_direct import _RUNTIME, build_hbg_callable, check_hbg_tree


@pytest.mark.platforms(["a2a3", "a2a3sim"])
@pytest.mark.device_count(2)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.manual(["a2a3"])
@pytest.mark.direct_mpi
@pytest.mark.parametrize("level", [3, 4])
def test_a3_hbg_direct_mpi(st_platform, st_device_ids, level, require_mpi):
    require_mpi(native=True, default_mpich=True)
    devices = [int(device) for device in st_device_ids[:2]]
    chips = [WorkerSpec(2, device_id=d) for d in devices]
    children = chips if level == 3 else [WorkerSpec(3, children=[chip]) for chip in chips]
    check_hbg_tree(build_hbg_callable(st_platform), platform=st_platform, spec=WorkerSpec(level, children=children))


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.direct_mpi
def test_default_hbg_accepts_bulk_host_inputs(st_platform, st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
    from tests.st.a2a3.host_build_graph.vector_example.test_vector_example import (  # noqa: PLC0415
        TestVectorExampleHostBuildGraph as _HbgVectorScene,
    )

    # Each input exceeds 1 MiB. The existing vector Callable computes one tile.
    tile_elements = 128 * 128
    bulk_elements = 17 * tile_elements
    scalar = Struct("<f")
    tile = Struct(f"<{tile_elements}f")
    chip = _HbgVectorScene().build_callable(st_platform)
    with (
        Worker(
            WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
            platform=st_platform,
            runtime=_RUNTIME,
        ) as worker,
        ExitStack() as buffers,
    ):
        handle = worker.register(chip)
        worker.init()
        assert worker._mpi_direct_worker_ids == [0]
        args = TaskArgs()
        for value, elements, tag in (
            (2.0, bulk_elements, TensorArgType.INPUT),
            (3.0, bulk_elements, TensorArgType.INPUT),
            (0.0, tile_elements, TensorArgType.OUTPUT_EXISTING),
        ):
            buffer = worker.create_buffer(elements * scalar.size)
            buffers.callback(worker.release_buffer, buffer)
            with buffer.host_view() as view:
                view[:] = scalar.pack(value) * elements
            args.add_tensor(buffer.tensor((elements,), DataType.FLOAT32), tag)

        worker.run(lambda orch, _, cfg: orch.submit_next_level(handle, args, cfg, worker=0))
        with buffer.host_view() as view:
            assert tile.unpack(view) == (42.0,) * tile_elements
