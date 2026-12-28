# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Disarming a cancelled launch must also disarm an already pending create fault."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="Requires pthread interposition")
def test_pending_create_after_marker_removal(tmp_path):
    template = Path(__file__).with_name("support").joinpath("sim_startup_fault.cpp").read_text()
    source = tmp_path / "fault.cpp"
    source.write_text(template.replace("@THREAD@", "sim-bind").replace("fail_creation = false", "fail_creation = true"))
    library = tmp_path / "fault.so"
    cxx = ["c++", "-std=c++17", "-pthread"]
    subprocess.run([*cxx, "-shared", "-fPIC", source, "-ldl", "-o", library], check=True, timeout=60)
    program = tmp_path / "retry.cpp"
    program.write_text(r"""
#include <cassert>
#include <cerrno>
#include <pthread.h>
#include <unistd.h>

pthread_key_t key;
void *bind_worker(void *) {
#ifdef __APPLE__
    assert(pthread_setname_np("sim-bind") == 0);
#else
    assert(pthread_setname_np(pthread_self(), "sim-bind") == 0);
#endif
    assert(pthread_setspecific(key, &key) == 0);
    return nullptr;
}

int main(int argc, char **argv) {
    pthread_t worker;
    assert(pthread_key_create(&key, nullptr) == 0);
    assert(pthread_create(&worker, nullptr, bind_worker, nullptr) == 0);
    assert(pthread_join(worker, nullptr) == 0);  // The parent now has a pending create fault.
    if (argc == 2) assert(unlink(argv[1]) == 0);
    const int rc = pthread_create(&worker, nullptr, bind_worker, nullptr);
    assert(rc == (argc == 2 ? 0 : EAGAIN));
    if (rc == 0) assert(pthread_join(worker, nullptr) == 0);
    pthread_key_delete(key);
}
""")
    binary = tmp_path / "retry"
    subprocess.run([*cxx, program, "-o", binary], check=True, timeout=60)
    marker = tmp_path / "armed"
    marker.touch()
    preload = "DYLD_INSERT_LIBRARIES" if sys.platform == "darwin" else "LD_PRELOAD"
    env = {**os.environ, preload: str(library), "SIM_STARTUP_FAULT_MARKER": str(marker)}
    # First prove the injection fires with the same schedule and the marker still present.
    subprocess.run([binary], env=env, check=True, timeout=10)
    subprocess.run([binary, marker], env=env, check=True, timeout=10)
