# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Each MPI chip executor uploads every registered slot exactly once at startup."""

from unittest.mock import MagicMock

from simpler import worker as worker_module
from simpler.task_interface import ChipCallable, CoreCallable
from simpler.worker import Worker

from simpler_setup.runtime_builder import RuntimeBuilder


def test_chip_rank_uploads_registered_slots_once(monkeypatch):
    native = MagicMock()
    monkeypatch.setattr(worker_module, "_ChipWorker", lambda: native)
    monkeypatch.setattr(RuntimeBuilder, "get_binaries", lambda *_: None)
    monkeypatch.setattr(worker_module, "_initialize_chip_runtime", lambda *args, **kwargs: None)
    chip = Worker(level=2, platform="a2a3sim", runtime="host_build_graph", _mpi_job_rank=True)
    core = CoreCallable.build(signature=[], binary=bytes.fromhex("00f06140"))
    first = ChipCallable.build(signature=[], func_name="entry", binary=b"first", children=[(2, core)])
    second = ChipCallable.build(signature=[], func_name="entry", binary=b"second", children=[(2, core)])
    chip.register(first)
    chip.register(second)
    chip.register(first)
    chip.init()
    assert [call.args for call in native.register_callable.call_args_list] == [(0, first), (1, second)]
