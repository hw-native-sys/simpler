# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Mailbox endpoint identity stays off the failure text and out of the next run."""

from __future__ import annotations

import struct

from _task_interface import (  # pyright: ignore[reportMissingImports]
    _ENDPOINT_FAILURE_IDENTITY_MAGIC,
    _decode_mailbox_endpoint_identity,
)
from simpler.task_interface import MAILBOX_ERROR_MSG_SIZE, MAILBOX_RUN_ENTRY_STRIDE
from simpler.worker import (
    _OFF_ENTRY_DISPATCH_ID,
    _OFF_ENTRY_ENDPOINT_DEVICE_ID,
    _OFF_ENTRY_ENDPOINT_IDENTITY_MAGIC,
    _OFF_ENTRY_ENDPOINT_RESOURCE_ID,
    _OFF_ENTRY_ERROR,
    _OFF_ENTRY_ERROR_TEXT,
    _OFF_ENTRY_LEASE_GENERATION,
    _OFF_ENTRY_RUN_ID,
    _OFF_ENTRY_SLOT_ID,
    _store_entry_endpoint_identity,
    _write_entry_endpoint_identity,
    _write_entry_error,
)

_KIND_OUT_OF_BOUNDS = 2
_OP_PAYLOAD_READ = 3
_RESOURCE_ID = 987654321
_DEVICE_ID = 4
_FAILED_TEXT = "finalize_native_run failed with code -9 (run_id=7 slot=1 generation=3 dispatch_id=4)"
_PER_ORCH_TEXT = "RuntimeError: L3-L2 region 7 expired after orchestration run"


def _parent_exception(entry: bytearray) -> RuntimeError:
    """The sentence the parent raises from an entry: the error code and error_text only."""
    code = struct.unpack_from("=i", entry, _OFF_ENTRY_ERROR)[0]
    raw = bytes(entry[_OFF_ENTRY_ERROR_TEXT : _OFF_ENTRY_ERROR_TEXT + MAILBOX_ERROR_MSG_SIZE])
    text = raw.split(b"\x00", 1)[0].decode("utf-8")
    return RuntimeError(f"LocalMailboxEndpoint child failed (worker_id=0, code={code}): {text}")


def _blank_entry() -> bytearray:
    return bytearray(MAILBOX_RUN_ENTRY_STRIDE)


def _put_failure(entry: bytearray, run_id: int, text: str, code: int = -9) -> None:
    struct.pack_into("=i", entry, _OFF_ENTRY_ERROR, code)
    encoded = text.encode("utf-8")
    entry[_OFF_ENTRY_ERROR_TEXT : _OFF_ENTRY_ERROR_TEXT + len(encoded)] = encoded
    struct.pack_into("=Q", entry, _OFF_ENTRY_RUN_ID, run_id)
    struct.pack_into("=Q", entry, _OFF_ENTRY_SLOT_ID, 1)
    struct.pack_into("=Q", entry, _OFF_ENTRY_LEASE_GENERATION, 3)
    struct.pack_into("=Q", entry, _OFF_ENTRY_DISPATCH_ID, 4)


def _put_identity(entry: bytearray, resource_id: int) -> None:
    struct.pack_into(
        "=IIII",
        entry,
        _OFF_ENTRY_ENDPOINT_IDENTITY_MAGIC,
        _ENDPOINT_FAILURE_IDENTITY_MAGIC,
        _KIND_OUT_OF_BOUNDS,
        _OP_PAYLOAD_READ,
        _DEVICE_ID,
    )
    struct.pack_into("=Q", entry, _OFF_ENTRY_ENDPOINT_RESOURCE_ID, resource_id)


def test_bypass_keeps_the_failure_sentence_and_records_the_resource_id() -> None:
    plain = _blank_entry()
    _put_failure(plain, 11, _FAILED_TEXT)
    noted = _blank_entry()
    _put_failure(noted, 12, _FAILED_TEXT)
    _put_identity(noted, _RESOURCE_ID)

    plain_exc = _parent_exception(plain)
    noted_exc = _parent_exception(noted)
    assert type(noted_exc) is type(plain_exc)
    assert str(noted_exc) == str(plain_exc)
    assert str(noted_exc) == (
        "LocalMailboxEndpoint child failed (worker_id=0, code=-9): "
        "finalize_native_run failed with code -9 (run_id=7 slot=1 generation=3 dispatch_id=4)"
    )
    assert "-9" in str(noted_exc)
    assert "region=" not in str(noted_exc)
    assert str(_RESOURCE_ID) not in str(noted_exc)
    assert noted_exc.__cause__ is None
    assert getattr(noted_exc, "__notes__", []) == []

    assert _decode_mailbox_endpoint_identity(bytes(plain)) is None
    recorded = _decode_mailbox_endpoint_identity(bytes(noted))
    assert recorded is not None
    assert recorded["provider_resource_id"] == _RESOURCE_ID
    assert recorded["device_id"] == _DEVICE_ID
    assert recorded["kind"] == _KIND_OUT_OF_BOUNDS
    assert recorded["op"] == _OP_PAYLOAD_READ


def test_reused_entry_without_a_new_identity_does_not_return_the_previous_resource() -> None:
    entry = _blank_entry()
    _put_failure(entry, 21, _FAILED_TEXT)
    _put_identity(entry, _RESOURCE_ID)
    first = _decode_mailbox_endpoint_identity(bytes(entry))
    assert first is not None
    assert first["provider_resource_id"] == _RESOURCE_ID

    struct.pack_into("=Q", entry, _OFF_ENTRY_RUN_ID, 22)
    struct.pack_into("=I", entry, _OFF_ENTRY_ENDPOINT_IDENTITY_MAGIC, 0)
    assert struct.unpack_from("=Q", entry, _OFF_ENTRY_ENDPOINT_RESOURCE_ID)[0] == _RESOURCE_ID
    assert _decode_mailbox_endpoint_identity(bytes(entry)) is None
    assert first["provider_resource_id"] == _RESOURCE_ID


def test_per_orch_failure_without_a_bypass_has_no_identity() -> None:
    entry = _blank_entry()
    _put_failure(entry, 31, _PER_ORCH_TEXT, code=1)
    before = _parent_exception(entry)
    after = _parent_exception(entry)
    assert type(after) is type(before)
    assert str(after) == str(before)
    assert str(after) == (
        "LocalMailboxEndpoint child failed (worker_id=0, code=1): "
        "RuntimeError: L3-L2 region 7 expired after orchestration run"
    )
    assert _decode_mailbox_endpoint_identity(bytes(entry)) is None


class _IdentitySource:
    def __init__(self, identity: dict[str, int] | None) -> None:
        self.identity = identity
        self.calls = 0

    def _take_endpoint_failure_identity(
        self, run_id: int, slot_id: int, generation: int, dispatch_id: int
    ) -> dict[str, int] | None:
        self.calls += 1
        assert (run_id, slot_id, generation, dispatch_id) == (41, 1, 3, 4)
        found = self.identity
        self.identity = None
        return found


def test_writing_the_identity_does_not_change_error_text() -> None:
    entry = _blank_entry()
    _put_failure(entry, 41, _FAILED_TEXT)
    view = memoryview(entry)
    _write_entry_error(view, 1, _FAILED_TEXT)
    error_text = bytes(entry[_OFF_ENTRY_ERROR_TEXT : _OFF_ENTRY_ERROR_TEXT + MAILBOX_ERROR_MSG_SIZE])
    source = _IdentitySource(
        {
            "magic": _ENDPOINT_FAILURE_IDENTITY_MAGIC,
            "kind": _KIND_OUT_OF_BOUNDS,
            "op": _OP_PAYLOAD_READ,
            "provider_resource_id": _RESOURCE_ID,
        }
    )
    _write_entry_endpoint_identity(view, source, _DEVICE_ID, failed=True)
    assert source.calls == 1
    assert bytes(entry[_OFF_ENTRY_ERROR_TEXT : _OFF_ENTRY_ERROR_TEXT + MAILBOX_ERROR_MSG_SIZE]) == error_text
    assert struct.unpack_from("=I", entry, _OFF_ENTRY_ENDPOINT_IDENTITY_MAGIC)[0] == _ENDPOINT_FAILURE_IDENTITY_MAGIC
    assert struct.unpack_from("=I", entry, _OFF_ENTRY_ENDPOINT_DEVICE_ID)[0] == _DEVICE_ID
    assert struct.unpack_from("=Q", entry, _OFF_ENTRY_ENDPOINT_RESOURCE_ID)[0] == _RESOURCE_ID

    _write_entry_endpoint_identity(view, source, _DEVICE_ID, failed=False)
    assert source.calls == 1
    assert struct.unpack_from("=I", entry, _OFF_ENTRY_ENDPOINT_IDENTITY_MAGIC)[0] == 0
    assert struct.unpack_from("=Q", entry, _OFF_ENTRY_ENDPOINT_RESOURCE_ID)[0] == 0
    assert bytes(entry[_OFF_ENTRY_ERROR_TEXT : _OFF_ENTRY_ERROR_TEXT + MAILBOX_ERROR_MSG_SIZE]) == error_text
    _store_entry_endpoint_identity(view, None, 0)
