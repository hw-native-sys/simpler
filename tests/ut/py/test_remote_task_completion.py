# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A node hook retires invocation state only after the real command loop drains."""

import socket
import struct
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
from simpler import remote_l3_session
from simpler.remote_l3_protocol import CallableKind, Frame, FrameHeader, FrameType, decode_frame
from simpler.task_interface import CallConfig, TaskArgs
from simpler.worker import Worker


@pytest.mark.parametrize("failure", [None, "native", "callback"])
def test_task_completed_runs_after_drain_before_completion(monkeypatch, failure):
    events = []
    digest = bytes.fromhex("ab" * 32)
    frames = iter(
        [
            Frame(FrameHeader(FrameType.TASK, 1, 3, 1), digest),
            Frame(FrameHeader(FrameType.TASK, 1, 3, 2), digest),
            Frame(FrameHeader(FrameType.SHUTDOWN, 1, 3, 3), b""),
        ]
    )
    replies = []

    class Connection:
        def sendall(self, data):
            reply = decode_frame(data)
            replies.append(reply)
            if reply.header.frame_type == FrameType.COMPLETION:
                events.append("reply")

    class InnerWorker:
        level = 3

        def run(self, fn, args, config):
            events.append("entry")
            fn(None, args, config)
            if failure == "native":
                raise RuntimeError("native DAG failed")
            events.append("drained")

    def completed():
        events.append("retire")
        if failure == "callback":
            raise RuntimeError("retirement failed")

    monkeypatch.setattr(remote_l3_session, "read_frame", lambda conn: next(frames))
    monkeypatch.setattr(
        remote_l3_session,
        "decode_task_payload",
        lambda data: SimpleNamespace(
            callable_digest=digest,
            args=None,
            config=CallConfig(),
        ),
    )
    monkeypatch.setattr(remote_l3_session, "_materialize_task_args", lambda *a, **k: (TaskArgs(), []))
    monkeypatch.setattr(remote_l3_session, "_level_capture_prefix", lambda prefix, worker: prefix)
    remote_l3_session._run_command_loop(
        cast(socket.socket, Connection()),
        {"session_id": 1, "worker_id": 3},
        cast(Worker, InnerWorker()),
        manifest_dispatch_registry={digest: lambda *args: None},
        task_completed=completed,
    )
    task_replies = [reply for reply in replies if reply.header.frame_type == FrameType.COMPLETION]
    assert len(task_replies) == 2
    expected = ["entry", "reply"] if failure == "native" else ["entry", "drained", "retire", "reply"]
    assert events == expected * 2
    assert [struct.unpack_from("<Qi", reply.payload)[1] for reply in task_replies] == [
        int(failure is not None),
        int(failure is not None),
    ]


@pytest.mark.parametrize("fatal, protected", [(False, False), (True, False), (True, True)])
def test_l2_task_rejection_or_terminal_failure(monkeypatch, fatal, protected):
    digest = bytes.fromhex("ab" * 32)
    frames = iter(
        (
            Frame(FrameHeader(FrameType.TASK, 1, 3, 1), b"reject" if not fatal else b"run"),
            Frame(FrameHeader(FrameType.TASK, 1, 3, 2), b"run"),
            Frame(FrameHeader(FrameType.SHUTDOWN, 1, 3, 3), b""),
        )
    )
    received = []
    replies = []
    worker = Mock(level=2, _global_node_domains={}, _buffer_exports={1: object()} if protected else {})
    if fatal:
        worker.run.side_effect = RuntimeError("device execution failed")

    def read(_conn):
        frame = next(frames)
        received.append(frame.header.frame_type)
        return frame

    def materialize(payload, *_args, **_kwargs):
        if payload == b"reject":
            raise ValueError("stale buffer reference")
        return TaskArgs(), []

    monkeypatch.setattr(remote_l3_session, "read_frame", read)
    monkeypatch.setattr(
        remote_l3_session,
        "decode_task_payload",
        lambda payload: SimpleNamespace(callable_digest=digest, args=payload, config=CallConfig()),
    )
    monkeypatch.setattr(remote_l3_session, "_materialize_task_args", materialize)
    monkeypatch.setattr(remote_l3_session, "_level_capture_prefix", lambda prefix, _worker: prefix)
    conn = Mock(sendall=lambda data: replies.append(decode_frame(data)))

    def run():
        remote_l3_session._run_command_loop(
            conn,
            {"session_id": 1, "worker_id": 3, "mpi_worker_path": "L4/L3[1]/L2[3]", "device_ids": [5]},
            worker,
            {(CallableKind.CHIP_CALLABLE, digest): Mock()},
        )

    if fatal and not protected:
        with pytest.raises(RuntimeError, match="device execution failed"):
            run()
        worker._close_framework.assert_called_once()
        assert received == [FrameType.TASK]
        assert [reply.header.frame_type for reply in replies] == [FrameType.HELLO]
    else:
        run()
        worker._close_framework.assert_not_called()
        assert received == [FrameType.TASK, FrameType.TASK, FrameType.SHUTDOWN]
        assert [struct.unpack_from("<Qi", reply.payload)[1] for reply in replies[1:]] == [1, int(fatal)]
        assert b"path=L4/L3[1]/L2[3] device=5" in replies[1].payload
        if protected:
            assert b"device execution failed" in replies[1].payload
            assert b"task admission is closed" in replies[2].payload
    worker.run.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
