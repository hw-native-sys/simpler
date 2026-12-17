# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Test-only L2 completion gate and MPI protocol observation for the HBG scene."""

from __future__ import annotations

import struct
from pathlib import Path

from simpler import remote_l3_session
from simpler.remote_l3_protocol import FrameType, StageAck
from simpler.worker import Worker


def install(root: str) -> None:
    directory = Path(root)
    armed = directory / "armed"
    release = directory / "release"
    events = directory / "events"
    held_run = None

    def record(*fields: object) -> None:
        with events.open("a", encoding="utf-8") as log:
            log.write(" ".join(map(str, fields)) + "\n")

    wait = Worker._wait_run_handle
    read_frame = remote_l3_session.read_frame
    send_frame = remote_l3_session.send_frame

    def hold_completion(worker, run_id, timeout):
        nonlocal held_run
        if worker.level == 2 and armed.exists() and not release.exists() and timeout is not None:
            if held_run is None:
                held_run = run_id
            if held_run == run_id:
                native = worker._chip_run_for(run_id)
                if native is not None and native.launched and not (directory / "entered").exists():
                    (directory / "entered").touch()
                # Leave the L2 Run owned and return to the command loop so it
                # can service stage requests. The device itself is not stalled.
                return False
        return wait(worker, run_id, timeout)

    def observe_command(conn):
        frame = read_frame(conn)
        if armed.exists():
            header = frame.header
            if header.frame_type == FrameType.TASK:
                record("task", header.sequence)
            elif header.frame_type == FrameType.TASK_ACTIVATE:
                (token,) = struct.unpack("<Q", frame.payload)
                record("activate", header.sequence, token)
        return frame

    def observe_reply(conn, header, payload=b""):
        # A warm-up reply can reach the parent before send_frame returns.
        # Snapshot the gate state before sending so it cannot join this trace.
        recording = armed.exists()
        send_frame(conn, header, payload)
        if not recording:
            return
        if header.frame_type == FrameType.TASK_STAGE_ACK:
            record("ack", header.sequence, StageAck(payload[0]).name)
        elif header.frame_type == FrameType.TASK_PROGRESS and len(payload) == 8:
            (token,) = struct.unpack("<Q", payload)
            record("prepared", token)
        elif header.frame_type == FrameType.COMPLETION:
            record("complete", header.sequence)

    Worker._wait_run_handle = hold_completion
    remote_l3_session.read_frame = observe_command
    remote_l3_session.send_frame = observe_reply
