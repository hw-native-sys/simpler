# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the A2/A3 host build with an isolated include search path."""

from tests.ut.py.a2a3.rdma_host_build import host_compile_command


def test_host_configures_rdma_with_only_pinned_isa_and_cann(tmp_path):
    cann = tmp_path / "cann"
    isa = tmp_path / "pto-isa"
    (cann / "lib64").mkdir(parents=True)
    (cann / "lib64/libhcomm.so").touch()
    host = host_compile_command(tmp_path, "tensormap_and_ringbuffer", cann, isa)["command"]
    assert "-DPTO_COMM_WORKSPACE_RDMA_SUPPORTED=1" in host
    assert "-DPTO_RDMA_BACKEND_IN_DIE_SUPPORTED" in host
    assert str(isa / "pkg_inc") in host
