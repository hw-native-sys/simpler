# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise the L2 rank's communicator ownership through encoded MPI controls."""

import ctypes
import struct
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, call

import pytest
from simpler import remote_l3_protocol as wire
from simpler import remote_l3_session
from simpler import worker as wm
from simpler.global_comm_domain import decode_domain_buffer_refs
from simpler.mpi_direct_runtime import _ExecutorFrameChannel

INIT = wire.ControlName.INIT_CHIP_COMM
ALLOC = wire.ControlName.ALLOC_CHIP_DOMAIN
RELEASE = wire.ControlName.RELEASE_CHIP_DOMAIN
OWNER = b"owner-l3"
BOOTSTRAP = wm._COMM_INIT_HEADER.pack(0, 1) + b"rootinfo\0"


def _alloc(*, members=(0,), rank=0, mask=0, ccu=1, name=b"", sizes=()):
    request = bytearray(wm._DOMAIN_REQ_HEADER.pack(7, len(members), rank, 64, len(sizes)))
    struct.pack_into("<I", request, wm._DOMAIN_WORKSPACE_MASK_OFFSET, mask)
    wm._DOMAIN_WORKSPACE_CONFIG.pack_into(request, wm._DOMAIN_WORKSPACE_CONFIG_OFFSET, 2, 512, ccu)
    request.extend(struct.pack(f"<{len(sizes)}Q", *sizes))
    request.extend(struct.pack(f"<{len(members)}I", *members))
    if name:
        request.extend(name.ljust(wm._CTRL_SHM_NAME_BYTES, b"\0"))
    return OWNER + request


def _release(*, abort=False, owner=OWNER):
    return owner + wm._DOMAIN_REQ_HEADER.pack(7, 1, 0, int(abort), 0)


@pytest.fixture
def chip():
    return Mock(
        pipeline_depth=1,
        has_fixed_memory_windows=False,
        comm_init=Mock(return_value=0x1234),
        comm_alloc_domain_windows=Mock(return_value=(0xC7, 0xB000, 4096)),
    )


def _run(chip, *commands):
    frames = []
    for seq, (op, data) in enumerate(commands, 1):
        body = struct.pack("<III", op, 1, len(data)) + data
        frames.append(wire.encode_frame(wire.FrameHeader(wire.FrameType.CONTROL, 1, 0, seq), body))
    frames.append(wire.encode_frame(wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, len(commands) + 1), b""))
    requests = iter(frames)
    responses = []
    conn = SimpleNamespace(
        receive_frame=lambda: wire.decode_frame(next(requests)),
        send_frame=lambda h, p: responses.append(wire.decode_frame(wire.encode_frame(h, p))),
    )
    worker = wm.Worker(level=2, platform="a2a3sim", runtime="tensormap_and_ringbuffer", _mpi_job_rank=True)
    worker._chip_worker = chip
    remote_l3_session._run_command_loop(
        cast(_ExecutorFrameChannel, conn), {"session_id": 1, "worker_id": 0, "platform": "a2a3sim"}, worker
    )
    assert responses[0].header.frame_type == wire.FrameType.HELLO
    replies = []
    for seq, (frame, (op, _)) in enumerate(zip(responses[1:], commands, strict=True), 1):
        assert frame.header == wire.FrameHeader(wire.FrameType.CONTROL_REPLY, 1, 0, seq, len(frame.payload))
        sequence, name, version, status, length = struct.unpack_from("<QIIiI", frame.payload)
        assert (sequence, name, version) == (seq, op, 1)
        message = frame.payload[24 : 24 + length].decode()
        size = struct.unpack_from("<I", frame.payload, 24 + length)[0]
        result = frame.payload[28 + length :]
        assert len(result) == size
        replies.append((status, message, result))
    return replies


@pytest.mark.parametrize("mask", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("ccu", [0, 1])
@pytest.mark.parametrize("name", [b"", b"host_config_window"])
def test_live_base_and_native_workspace_parameters(chip, mask, ccu, name):
    replies = _run(
        chip,
        (INIT, BOOTSTRAP),
        (INIT, BOOTSTRAP),
        (ALLOC, _alloc(mask=mask, ccu=ccu, name=name)),
        (RELEASE, _release()),
        (RELEASE, _release()),
    )
    assert all(r[:2] == (0, "") for r in replies)
    assert wire.decode_chip_domain_outcome(replies[2][2]) == (1, 4096, "", b"")
    chip.comm_init.assert_called_once_with(0, 1, "rootinfo")
    handle, allocation, members, rank, size, receipt = chip.comm_alloc_domain_windows.call_args.args
    assert (handle, allocation, members, rank, size) == (0x1234, 7, [0], 0, 64) and receipt > 0
    assert chip.comm_alloc_domain_windows.call_args.kwargs == {
        "workspace_mask": mask,
        "urma_jetties_per_aiv": 2,
        "urma_sq_depth": 512,
        "ccu_mode": ccu,
        **({"host_shm_name": name.decode()} if name else {}),
    }
    chip.comm_release_domain_windows.assert_called_once_with(0x1234, 7, 1, 0)


@pytest.mark.parametrize("failure", [0, RuntimeError("bootstrap failed")])
def test_failed_bootstrap_can_retry_without_publishing_a_base(chip, failure):
    chip.comm_init.side_effect = [failure, 0x42]
    cold, failed, refused, unknown, retried, allocated, released = _run(
        chip,
        (ALLOC, _alloc()),
        (INIT, BOOTSTRAP),
        (ALLOC, _alloc()),
        (RELEASE, _release()),
        (INIT, BOOTSTRAP),
        (ALLOC, _alloc()),
        (RELEASE, _release()),
    )
    assert cold[0] and failed[0] and refused[0]
    expected = "bootstrap failed" if failure else "no base communicator"
    assert expected in failed[1]
    assert all(r[:2] == (0, "") for r in [unknown, retried, allocated, released])
    assert chip.comm_init.call_args_list == [call(0, 1, "rootinfo")] * 2
    assert chip.comm_alloc_domain_windows.call_count == 1 and chip.comm_alloc_domain_windows.call_args.args[0] == 0x42
    chip.comm_release_domain_windows.assert_called_once_with(0x42, 7, 1, 0)


@pytest.mark.parametrize(
    "bad",
    [
        wm._COMM_INIT_HEADER.pack(0, 2) + b"rootinfo\0",
        wm._COMM_INIT_HEADER.pack(0, 1) + b"other\0",
        wm._COMM_INIT_HEADER.pack(1, 2) + b"rootinfo\0",
        BOOTSTRAP + b"trailing",
        BOOTSTRAP + b"\0",
    ],
)
def test_invalid_bootstrap_preserves_live_configuration(chip, bad):
    ready, conflict, same, allocated, released = _run(
        chip, (INIT, BOOTSTRAP), (INIT, bad), (INIT, BOOTSTRAP), (ALLOC, _alloc()), (RELEASE, _release())
    )
    assert conflict[0]
    assert all(r[:2] == (0, "") for r in [ready, same, allocated, released])
    chip.comm_init.assert_called_once()
    chip.comm_release_domain_windows.assert_called_once_with(0x1234, 7, 1, 0)


@pytest.mark.parametrize("bad", [_alloc() + b"X", _alloc(members=(0, 0)), _alloc(members=(1,)), _alloc(rank=1)])
def test_invalid_domain_table_leaves_allocation_id_available(chip, bad):
    ready, denied, valid, duplicate, foreign, released = _run(
        chip,
        (INIT, BOOTSTRAP),
        (ALLOC, bad),
        (ALLOC, _alloc()),
        (ALLOC, _alloc()),
        (RELEASE, _release(owner=b"alien-l3")),
        (RELEASE, _release()),
    )
    assert denied[0] and duplicate[0] and foreign[0]
    assert all(r[:2] == (0, "") for r in [ready, valid, released])
    chip.comm_alloc_domain_windows.assert_called_once()
    chip.comm_release_domain_windows.assert_called_once_with(0x1234, 7, 1, 0)


@pytest.mark.parametrize("ownership", [0, 1, 2])
def test_physical_abort_follows_ownership_receipt_and_retries_failed_cleanup(chip, ownership):
    def create(_handle, _allocation, _members, _rank, _size, receipt, **_kwargs):
        ctypes.c_uint64.from_address(receipt).value = ownership
        raise RuntimeError("physical allocation interrupted")

    chip.comm_alloc_domain_windows.side_effect = create
    chip.comm_abort_domain_windows.side_effect = [RuntimeError("abort interrupted"), None]
    _, allocation, first, retry, replay = _run(
        chip,
        (INIT, BOOTSTRAP),
        (ALLOC, _alloc()),
        (RELEASE, _release(abort=True)),
        (RELEASE, _release(abort=True)),
        (RELEASE, _release(abort=True)),
    )
    assert allocation[:2] == (0, "")
    assert wire.decode_chip_domain_outcome(allocation[2]) == (ownership, 0, "physical allocation interrupted", b"")
    assert retry[:2] == replay[:2] == (0, "")
    if ownership == wm._DOMAIN_REPLY_REJECTED:
        assert first[:2] == (0, "")
        chip.comm_abort_domain_windows.assert_not_called()
    else:
        assert first[0] and "abort interrupted" in first[1]
        assert chip.comm_abort_domain_windows.call_args_list == [call(0x1234, 7, 1, 0)] * 2
    chip.comm_release_domain_windows.assert_not_called()


def test_domain_buffer_references_bind_only_committed_allocation_and_change_after_release(chip):
    requests = [(ALLOC, _alloc(sizes=(8, 24))), (RELEASE, _release())] * 2
    ready, first, closed, second, closed_again = _run(chip, (INIT, BOOTSTRAP), *requests)
    assert all(r[:2] == (0, "") for r in (ready, first, closed, second, closed_again))
    refs = []
    for result in [first[2], second[2]]:
        owned, size, error, data = wire.decode_chip_domain_outcome(result)
        assert (owned, size, error) == (1, 4096, "")
        entries = decode_domain_buffer_refs(data)
        assert len(entries) == 2
        refs.extend(reference_id for _, reference_id, _ in entries)
        assert all(generation == 1 for _, _, generation in entries)
    assert len(set(refs)) == 4
    assert chip.comm_release_domain_windows.call_args_list == [call(0x1234, 7, 1, 0)] * 2
