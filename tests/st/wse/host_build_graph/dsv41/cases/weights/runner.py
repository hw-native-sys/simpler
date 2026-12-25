# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compare whole-operator outputs with the independent CPU reference."""

import json
import os
import struct
from collections import Counter
from pathlib import Path

import numpy as np
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from simpler_setup.runtime_builder import RuntimeBuilder
from simpler_setup.tools.wse.barrier_records import associate, read_records
from simpler_setup.tools.wse.memory_capture import dispatch_files
from tests.st.wse.host_build_graph.dsv41.cases.common.placement import check_endpoint
from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import check_projection
from tests.st.wse.host_build_graph.dsv41.operators.weights import program

from . import application


def _read(worker, address, nbytes):
    buffer = worker.create_buffer(nbytes)
    try:
        worker.copy_from(buffer, address)
        return bytes(buffer.host_view())
    finally:
        worker.release_buffer(buffer)


def compare(actual, expected, *, exact=False, atol=0, rtol=0, max_nrms=None):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    if exact or (atol == 0 and rtol == 0):
        np.testing.assert_array_equal(actual, expected)
        return
    # The pinned source final_outputs judges each declared owner separately.
    for value, ref in zip(actual, expected, strict=True):
        delta = value.astype("f8") - ref
        assert np.isfinite(delta).all()
        assert np.all(np.abs(delta) <= atol + rtol * np.abs(ref)), float(np.max(np.abs(delta)))
        if max_nrms is not None:
            assert np.linalg.norm(delta) <= max_nrms * np.linalg.norm(ref.astype("f8"))


def _outputs(deployment):
    result = {}
    for name, views in deployment.output_bindings().items():
        values = []
        for address, nbytes in views:
            payload = _read(deployment.worker, address, nbytes)
            if name == "q_gather":
                value = np.frombuffer(payload, "u1").reshape(8, 2176)
            elif name in ("latent_out", "latent_k64", "weights"):
                shape = {"latent_out": (8, 512), "latent_k64": (4, 64), "weights": (8, 32)}[name]
                value = (np.frombuffer(payload, "<u2").astype("<u4") << 16).view("<f4").reshape(shape)
            elif name == "c2_state":
                value = np.frombuffer(payload, "<f4").reshape(2, 64)
            else:
                value = np.frombuffer(payload, "<f4").reshape(1, 512)
            values.append(value)
        result[name] = np.stack(values)
    return result


def _check_arenas(deployment, rows, members, *, offset=16 * 1024 * 1024):
    slots = [0] * 4
    for rank, member in enumerate(members):
        child = member % 4
        block = slots[child]
        slots[child] += 1
        core = rows[child][block]
        assert deployment.ranks[child][block] == rank and deployment.placement[rank] == (child, core)
        window = deployment.worker.device_memory(worker_id=child).get_base_addr(coreid=core)
        assert deployment.addresses[rank] == window + offset
        check_endpoint(deployment.worker, deployment.allocations[rank], deployment.device_ids, child, core)
    assert slots == [20] * 4


def _check_launches(config, entry, rows, devices, transfers=None):
    sync = os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1"
    if not sync and config.enable_chip_swimlane != 2:
        return
    path = Path(config.output_prefix)
    folders = {}
    for file in dispatch_files(path, "dispatch_identity.json"):
        identity = json.loads(file.read_bytes())
        if identity["callable_digest"] == entry.handle.digest.hex():
            folders[file.parent] = identity["chip_rank"]
    assert len(folders) == 4 and set(folders.values()) == set(range(4))
    if sync:
        events, _, issues = read_records(
            path, folders=list(folders), capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID")
        )
        _, groups = associate(events, issues)
        assert not issues
        phases = {3: (rows, 3)}
        if transfers is not None:
            phases[transfers.group] = transfers.rows, 2
        seen = Counter()
        for barrier in groups:
            sample = barrier["arrivals"][0]
            if sample["kind"] != "group":
                continue
            group = sample["group_id"]
            seen[group] += 1
            selected, _ = phases[group]
            expected = sorted(
                (devices[c], core, pe, b)
                for c, row in enumerate(selected)
                for b, core in enumerate(row)
                for pe in range(4)
            )
            assert barrier["complete"] and len(barrier["arrivals"]) == len(expected)
            for rank, wanted in enumerate(expected):
                r = barrier["arrivals"][rank]
                assert r["group_id"] == group
                assert (r["device_id"], r["core_id"], r["pe_id"], r["block_idx"]) == wanted
        assert seen == {group: count for group, (_, count) in phases.items()}
    if config.enable_chip_swimlane == 2:
        for folder, child in folders.items():
            observed = json.loads((folder / "chip_swimlane_records.json").read_bytes())
            expected = [rows[child]]
            if transfers is not None and transfers.rows[child]:
                expected.insert(0, transfers.rows[child])
            seen = []
            for task in observed["tasks"]:
                assert task["sync_start"]
                actual = sorted(
                    (r["block_idx"], r["core_id"], r["pe_id"])
                    for r in observed["pe_records"]
                    if r["task_id"] == task["task_id"] and r["kind"] == "KERNEL_BEGIN"
                )
                sites = tuple(core for _, core, pe in actual if pe == 0)
                assert task["block_num"] == len(sites)
                assert actual == [(i, core, pe) for i, core in enumerate(sites) for pe in range(4)]
                seen.append(sites)
            assert Counter(seen) == Counter(expected)


def _check_reduction(worker, deployment):
    owner = deployment.owner
    assert owner == 37
    result = _read(worker, deployment.reduced[0].address, 1024)
    for row in range(8):
        rank = (owner + row) % 80
        source = deployment.reduced[row]
        assert _read(worker, source.address, 128) == result[128 * row : 128 * (row + 1)]
        assert (source.child, source.core) == deployment.placement[rank]

    def table(base, entries):
        data = _read(worker, base, 40 * len(entries))
        for i, e in enumerate(entries):
            assert struct.unpack_from("<QQQIIII", data, i * 40) == (
                e.address.base,
                0,
                e.nbytes,
                e.device_id,
                e.core,
                1,
                0,
            )

    for rank, address in enumerate(deployment.addresses):
        child, core = deployment.placement[rank]
        header = struct.unpack("<11I20x", _read(worker, address, 64))
        assert header[:3] == (rank, owner, deployment.device_ids[child])
        assert header[7] == (rank - owner) % 80 and header[10] == deployment.arenas[rank].nbytes
        if header[7] < 8:
            assert header[8] > 0
            table(address + header[8], [e.slice(header[7] * 128, 128) for e in deployment.partials])
        else:
            assert header[8] == 0
        if rank == owner:
            assert address + header[6] == deployment.weight.address
            table(address + header[9], deployment.reduced[1:])
        else:
            assert header[6] == header[9] == 0
        assert (deployment.inputs[rank].child, deployment.inputs[rank].core) == (child, core)


def run_case(case, work, *, platform="wsesim", chip_level=0, placement=None, device_ids=(0, 1, 2, 3)):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(os.environ["DSV41_PROFILE"]).read_text())
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in device_ids]),
        platform=platform,
        runtime="host_build_graph",
        transport="mailbox",
    )
    try:
        compiled = program.build(platform, build_dir=work / "build", pto_isa_root=None)
        worker.init()

        def run(inputs):
            deployment = program.prepare(
                worker,
                inputs,
                placement=placement,
                device_ids=device_ids,
            )
            config = CallConfig()
            config.enable_chip_swimlane = chip_level
            config.enable_dep_gen = True
            config.output_prefix = str(work / "capture")
            entry = compiled.register(deployment)
            completion = deployment.launch(entry, config=config)
            entry.wait(completion, timeout=600)
            check_projection(config.output_prefix, device_ids, binding=deployment, entry=entry.handle)
            if placement is not None:
                _check_arenas(deployment, placement, range(80))
                check_endpoint(worker, deployment.weight, device_ids, 1, placement[1][9])
                _check_launches(config, entry, placement, device_ids)
            _check_reduction(worker, deployment)
            if case == "sum_fixture":
                for ep, source in zip(deployment.inputs, inputs["fixtures"], strict=True):
                    assert _read(worker, ep.address, ep.nbytes) == source.tobytes()
            result = _outputs(deployment)
            entry.retire(completion)
            deployment.batch.close()
            return result

        application.example(case, run, compare)
        return {"case": case, "status": "PASS"}
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous
