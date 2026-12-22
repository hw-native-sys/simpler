# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Trace the submitted C2 rank words and the in-SRAM receiver tables through their real inputs."""

import json
import os
import struct
from collections import Counter
from pathlib import Path

import pytest
from simpler.task_interface import TaskArgs, TensorArgType
from simpler.wse import SramBinding

from simpler_setup.tools.wse.barrier_records import associate, endpoint, read_records
from simpler_setup.tools.wse.memory_capture import dispatch_files
from tests.st.wse.host_build_graph.dsv41.cases.common.placement import check_endpoint
from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as storage


def check_table(worker, target, sources, read):
    raw = read(worker, target.address, target.nbytes)
    record = struct.Struct("<QQQIIII")
    assert target.nbytes == record.size * len(sources)
    for rank, e in enumerate(sources):
        actual = record.unpack_from(raw, rank * record.size)
        assert actual == (e.address.base, 0, e.nbytes, e.device_id, e.core, 1, 0)


def check_invalid_writers(binding, entry):
    """Mutate the actual rank argument, preserving all other independent launch operands."""
    assert binding.cache is not None and sum(mask.bit_count() for mask in binding.writer_masks) == 4
    original = binding.arguments[0]
    for bit in (16, 36):
        changed = TaskArgs()
        for index in range(original.tensor_count()):
            changed.add_tensor(original.tensor(index), original.tag(index), transfer=original.transfer(index))
        for index in range(original.scalar_count()):
            changed.add_scalar(original.scalar(index) ^ (1 << bit if index == 22 else 0))
        with pytest.MonkeyPatch.context() as guard:
            guard.setattr(binding, "arguments", (changed, *binding.arguments[1:]))
            guard.setattr(
                binding.worker, "submit", lambda *a, **kw: pytest.fail("invalid C2 writer reached submission")
            )
            with pytest.raises(ValueError, match="writer mask"):
                binding.launch(entry)
    binding.validate()


def _check_home(binding, args, child, rank, header):
    assert header[1] == rank
    home = binding.cache["pool"]["home_tensors"][child]
    pinned = dict(binding.indirect)[child]
    assert pinned.tensor(0) == home and pinned.tag(0) == TensorArgType.INOUT
    base = int.from_bytes(home.buffer.body, "little") + home.byte_offset
    assert args.scalar(23) == base
    for n in range(binding.options["batches"]):
        slot = header[13 + n]
        position = binding.options["start"] // 2 + rank + n * 4
        assert slot == 128 * int(binding.cache["table"][position // 128]) + position % 128
        region = binding.pool_updates[rank + n * 4]
        assert region.size == 320 and base + 320 * slot in region.starts


def check_placement(binding, members, read, *, placement=None, sources=()):
    worker, devices = binding.worker, binding.device_ids
    assert isinstance(binding.batch, SramBinding) and binding.batch.worker is worker
    static = {
        "header",
        "wk",
        "wg",
        "table",
        "routes",
        "gamma",
        "carry",
        "rotation",
        "latent_table",
        "x0",
        "x1",
        "source0",
        "source1",
    }
    expected = {(e.address.base, e.nbytes) for (_, name), e in binding.fields.items() if name in static}
    assert {(a, r.size) for r in binding.image.regions for a in r.starts} == expected
    assert binding.image.readers == 1
    for rank, name in ((0, "wk"), (79, "wg"), (0, "table"), (7, "latent_table")):
        field = binding.fields[rank, name]
        for offset in (0, field.nbytes - 1):
            with pytest.raises(ValueError, match="retained fixed content reader"):
                storage.preflight(worker, [storage.region(name, field.address + offset, 1)])
    binding.validate()
    partials = [binding.fields[r, "kg"] for r in range(80)]
    assert len({(e.device_id, e.core) for e in partials}) == 80
    ranks = [[] for _ in devices]
    for r, owner in enumerate(members):
        ranks[owner % 4].append(r)
    assert tuple(map(tuple, ranks)) == binding.ranks
    assert len(binding.arguments) == 4
    reductions = set()
    for child, row in enumerate(ranks):
        args = binding.arguments[child]
        assert args.tensor_count() == 40 and args.scalar_count() == 44
        assert args.scalar(0) == child and args.scalar(1) == 3
        assert tuple(args.scalar(4 + c) for c in range(4)) == tuple(devices)
        bits = args.scalar(22)
        assert not (bits & 0xC000) and not bits >> 36
        assert bits >> 16 == binding.writer_masks[child]
        assert not (args.scalar(20) >> 63 or args.scalar(21) >> 63)
        for i, r in enumerate(row):
            core = placement[child][i] if placement is not None else members[r] // 4
            assert (args.scalar(8 + 3 * child + i // 12) >> (5 * (i % 12))) & 31 == core
            assert (args.scalar(20 + i // 9) >> (7 * (i % 9))) & 127 == r
            assert bool((bits >> (16 + i)) & 1) == (binding.cache is not None and r < 4)
            frame = binding.frames[r]
            check_endpoint(worker, frame, devices, child, core)
            window = worker.device_memory(worker_id=child).get_base_addr(coreid=core)
            assert frame.address == window + 16 * 1024**2
            actual = args.tensor(2 * i)
            assert actual.buffer.identity == frame.address.identity and actual.byte_offset == 16 * 1024**2
            header = struct.unpack("<16I", read(worker, frame.address, 64))
            if binding.cache is not None and r < 4:
                _check_home(binding, args, child, r, header)
            if header[0] != 0xFFFFFFFF:
                assert header[0] not in reductions
                reductions.add(header[0])
                directory = binding.fields[r, "table"]
                assert frame.address + header[4] == directory.address
                check_table(worker, directory, partials, read)
            else:
                assert not header[4] and (r, "table") not in binding.fields
            if r < 8:
                state = binding.fields[r, "state"]
                check_endpoint(worker, state, devices, child, core)
                check_endpoint(worker, binding.fields[r, "latent"], devices, child, core)
                assert header[2] == header[3] == r and state.nbytes == 512
                latent = [
                    binding.fields[b, "normalized"].slice(128 * (r - int(r > b)), 128) for b in range(4) if b != r
                ]
                check_table(worker, binding.fields[r, "latent_table"], latent, read)
            for n, source in enumerate(sources):
                e = source["shards"][r]["endpoint"]
                assert binding.source_bindings[n][r][0] is e
                table = binding.fields.get((r, f"source{n}"))
                if (e.child, e.core) == (child, core):
                    assert table is None
                    expected = e.address.base
                else:
                    check_endpoint(worker, table, devices, child, core)
                    check_table(worker, table, [e.slice(128 * j, 128) for j in range(8)], read)
                    expected = table.address.base
                value = args.tensor(2 * i + 1)
                pointer = (
                    int.from_bytes(value.buffer.body, "little") + value.byte_offset if n == 0 else args.scalar(24 + i)
                )
                assert pointer == expected
    assert reductions == set(range(64))
    assert sum(mask.bit_count() for mask in binding.writer_masks) == (4 if binding.cache is not None else 0)


def check_launches(config, entry, binding, *, runs, expected_rounds):
    sync = os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1"
    if not sync and config.enable_chip_swimlane != 2:
        return
    path = Path(config.output_prefix)
    folders = [
        p.parent
        for p in dispatch_files(path, "dispatch_identity.json")
        if json.loads(p.read_bytes())["callable_digest"] == entry.digest.hex()
    ]
    assert len(folders) == 4 * runs
    devices = binding.device_ids
    expected = sorted(
        (d, binding.placement[r][1], pe) for c, d in enumerate(devices) for r in binding.ranks[c] for pe in range(4)
    )
    if sync:
        events, headers, issues = read_records(
            path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID")
        )
        kernels, rounds = associate(events, issues)
        assert not issues and len(headers) == 4 * runs and len(kernels) == 320 * runs
        epochs = Counter()
        for group in rounds:
            sample = group["arrivals"][0]
            if sample["kind"] != "group":
                continue
            assert group["complete"] and sample["group_id"] == 3
            for side in ("arrivals", "releases"):
                assert len(group[side]) == len(expected)
                for rank, item in group[side].items():
                    assert endpoint(item) == expected[rank]
                    assert item["group_index"] == devices.index(item["device_id"])
            epochs[sample["run_id"]] += 1
        assert len(epochs) == runs and set(epochs.values()) == {expected_rounds}
    if config.enable_chip_swimlane == 2:
        for folder in folders:
            records = json.loads((folder / "chip_swimlane_records.json").read_bytes())
            child = json.loads((folder / "dispatch_identity.json").read_bytes())["chip_rank"]
            (task,) = records["tasks"]
            assert task["block_num"] == 20 and task["sync_start"]
            observed = sorted(
                (r["block_idx"], r["core_id"], r["pe_id"]) for r in records["pe_records"] if r["kind"] == "KERNEL_BEGIN"
            )
            assert observed == [
                (i, binding.placement[r][1], pe) for i, r in enumerate(binding.ranks[child]) for pe in range(4)
            ]
