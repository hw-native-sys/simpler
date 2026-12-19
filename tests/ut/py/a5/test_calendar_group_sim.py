# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise Calendar admission through two native A5 simulator processes."""

import json
import struct

import pytest
from simpler.task_interface import ChipCallable, CoreCallable, TaskArgs
from simpler.worker import Worker

from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root

_ORCH = """
#include "orchestration_api.h"
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &) {
    SIMPLER_SCOPE_GUARD();
    const uint32_t rank = rt_calendar_rank();
    CoreTaskArgs args;
    const auto task = rt_submit_aiv_task(rank, args);
    const CalendarPort port{1, rank ? CalendarPortRole::Receive : CalendarPortRole::Publish, 0, 1, CONTRIBUTION, 1,
                            3, rank ? 1u : 2u, 0, 0, 0, 0, 0};
    rt_register_communication(task.task_id(), &port, 1);
}
"""

# CPU simulation only. A file-backed shared page models the published payload,
# last consumer and visible reset, with no dependence on virtual address equality.
_KERNEL = """
#include <chrono>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
extern "C" void kernel_entry() {
    int fd = open(WINDOW, O_RDWR);
    if (fd < 0) return;
    auto *words = static_cast<unsigned *>(mmap(nullptr, 16, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    close(fd);
    if (words == MAP_FAILED) return;
    if (!RANK) {
        const unsigned value = ++words[0];
        __atomic_store_n(words + 1, value, __ATOMIC_RELEASE);
    } else {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!__atomic_load_n(words + 1, __ATOMIC_ACQUIRE) && std::chrono::steady_clock::now() < end) {}
        words[2] += __atomic_exchange_n(words + 1, 0u, __ATOMIC_ACQ_REL);
        ++words[3];
    }
    munmap(words, 16);
}
"""


@pytest.fixture(scope="module")
def communication_program(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("calendar")

    compiler = KernelCompiler("a5sim")
    window = tmp_path / "window"
    window.write_bytes(bytes(16))
    children = []
    for rank in range(2):
        source = tmp_path / f"rank{rank}.cpp"
        source.write_text(f"#define WINDOW {json.dumps(str(window))}\n#define RANK {rank}\n" + _KERNEL)
        kernel = compiler.compile_incore(str(source), core_type="aiv", pto_isa_root=ensure_pto_isa_root())
        children.append((rank, CoreCallable.build(signature=[], binary=kernel)))

    def build(contribution):
        orch = tmp_path / "orch.cpp"
        orch.write_text(f"#define CONTRIBUTION {contribution}\n" + _ORCH)
        return ChipCallable.build(
            signature=[],
            func_name="aicpu_orchestration_entry",
            binary=compiler.compile_orchestration("host_build_graph", str(orch)),
            children=children,
        )

    return window, build("1"), build("(rank + 1)")


@pytest.mark.ut_arches("a5")
@pytest.mark.parametrize(
    ("disable_pgo", "samples", "valid"), [(False, 1, True), (False, 3, True), (True, 0, True), (False, 1, False)]
)
def test_group_simulated_publish_receive(communication_program, disable_pgo, samples, valid):
    window, program, mismatched_routes = communication_program
    window.write_bytes(bytes(16))
    with Worker(
        level=3,
        device_ids=[0, 1],
        num_sub_workers=0,
        platform="a5sim",
        runtime="host_build_graph",
        disable_pgo=disable_pgo,
    ) as worker:
        handle = worker.register(program if valid else mismatched_routes)
        worker.init()

        def parent(orch, _args, config):
            config.outer_calendar_hash = 0
            members = [handle, handle] if samples == 3 else handle
            args = [TaskArgs(), TaskArgs()]
            if samples == 1 and valid:
                # A dynamic scalar can change without changing the declared bucket.
                args[1].add_scalar(7 if epoch <= 3 else 8)
            orch.submit_next_level_group(members, args, config, workers=[0, 1], calendar_group=spec)

        for epoch in range(1, 6):
            spec = {
                "version": 1,
                "workers": [0, 1],
                "domain": int.from_bytes(worker._owner_instance_id, "big"),
                "samples": samples,
                "generation": 1,
                "storage": [(1, window.stat().st_ino, 1, 0, True, epoch)],
                "completion_covers_reset": True,
            }
            if not valid:
                with pytest.raises(RuntimeError, match="prepare_native_run failed"):
                    worker.run(parent)
                assert window.read_bytes() == bytes(16)
                return
            worker.run(parent)
            assert struct.unpack("=4I", window.read_bytes()) == (epoch, 0, epoch * (epoch + 1) // 2, epoch)
