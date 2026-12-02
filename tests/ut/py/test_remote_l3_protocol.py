# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import struct

import pytest
from simpler.remote_l3_protocol import (
    MAX_ERROR_BYTES,
    REMOTE_BUFFER_ACCESS_READ,
    CallableKind,
    ControlName,
    ExportBufferResult,
    ImportBufferResult,
    RemoteAddressSpace,
    RemoteRegistryTarget,
    decode_export_buffer_result,
    decode_register_callable_command,
    decode_task_payload,
    encode_completion,
    encode_control_reply,
    encode_export_buffer_result,
    encode_import_buffer_result,
    encode_register_callable_command,
)


def _oversized_multibyte_error_message():
    multi_byte = chr(0x20AC)
    return multi_byte * (MAX_ERROR_BYTES // len(multi_byte.encode("utf-8")) + 1)


def test_task_payload_decode_preserves_scope_stats_config():
    prefix = b"/tmp/remote-scope"
    config = struct.pack("<6i12Q", 5, 0, 0, 0, 0, 1, 8, 16, 32, 64, 1024, 2048, 4096, 8192, 4, 5, 6, 7)
    config += struct.pack("<I", len(prefix)) + prefix
    args = struct.pack("<5I", 0, 0, 0, 0, 0)
    wire = (b"\xab" * 32) + struct.pack("<QQIII", 4, 7, 3, 1, 2) + config + args

    payload = decode_task_payload(wire)

    assert (payload.dispatch.run_id, payload.dispatch.dispatch_id, payload.dispatch.group_index) == (4, 7, 1)
    assert payload.config.aicpu_thread_num == 5
    assert payload.config.enable_scope_stats is True
    assert payload.config.output_prefix == prefix.decode()
    assert payload.config.runtime_env.ring_task_window == [8, 16, 32, 64]
    assert payload.config.runtime_env.ring_heap == [1024, 2048, 4096, 8192]
    assert payload.config.runtime_env.ring_dep_pool == [4, 5, 6, 7]


@pytest.mark.parametrize(
    "registry, kind",
    [
        (RemoteRegistryTarget.REMOTE_TASK_DISPATCHER, CallableKind.PYTHON_IMPORT),
        (RemoteRegistryTarget.REMOTE_CHIP_WORKER, CallableKind.CHIP_CALLABLE),
    ],
)
def test_register_callable_command_round_trips_target(registry, kind):
    digest = b"\x12" * 32
    target = b"pkg.mod:remote_entry"
    encoded = encode_register_callable_command(
        registry,
        kind,
        digest,
        1,
        target,
    )

    decoded = decode_register_callable_command(encoded)

    assert decoded.target_registry == registry
    assert decoded.callable_kind == kind
    assert decoded.digest == digest
    assert decoded.payload_version == 1
    assert decoded.payload == target


def test_completion_rejects_oversized_utf8_error_message():
    message = _oversized_multibyte_error_message()

    with pytest.raises(ValueError, match="completion error message too long"):
        encode_completion(1, 1, message)


def test_control_reply_rejects_oversized_utf8_error_message():
    message = _oversized_multibyte_error_message()

    with pytest.raises(ValueError, match="control reply error message too long"):
        encode_control_reply(1, ControlName.PREPARE_CALLABLE, 1, 1, message)


def _export_result(**overrides):
    fields = {
        "owner_worker_id": 1,
        "buffer_id": 2,
        "generation": 3,
        "address_space": RemoteAddressSpace.REMOTE_WINDOW,
        "offset": 0,
        "nbytes": 4,
        "export_id": 5,
        "remote_addr": 0,
        "rkey_or_token": 0,
        "ub_ldst_va": 0,
        "access_flags": REMOTE_BUFFER_ACCESS_READ,
        "transport_profile": "sim",
        "transport_descriptor": b"",
    }
    fields.update(overrides)
    return ExportBufferResult(**fields)


def _import_result(**overrides):
    fields = {
        "importer_worker_id": 1,
        "owner_worker_id": 2,
        "buffer_id": 3,
        "generation": 4,
        "import_id": 5,
        "address_space": RemoteAddressSpace.REMOTE_WINDOW,
        "offset": 0,
        "nbytes": 4,
        "remote_addr": 0,
        "rkey_or_token": 0,
        "ub_ldst_va": 0,
        "access_flags": REMOTE_BUFFER_ACCESS_READ,
        "transport_profile": "sim",
        "import_descriptor": b"",
    }
    fields.update(overrides)
    return ImportBufferResult(**fields)


@pytest.mark.parametrize(
    "field,value",
    [
        ("owner_worker_id", -1),
        ("buffer_id", 0),
        ("generation", 0),
    ],
)
def test_export_buffer_result_rejects_invalid_live_identity(field, value):
    with pytest.raises(ValueError, match="live owner buffer identity"):
        encode_export_buffer_result(_export_result(**{field: value}))


@pytest.mark.parametrize(
    "field,value",
    [
        ("owner_worker_id", -1),
        ("buffer_id", 0),
        ("generation", 0),
    ],
)
def test_export_buffer_result_decode_rejects_invalid_live_identity(field, value):
    encoded = encode_export_buffer_result(_export_result())
    values = list(struct.unpack_from("<iQQ", encoded, 0))
    values[["owner_worker_id", "buffer_id", "generation"].index(field)] = value
    corrupted = struct.pack("<iQQ", *values) + encoded[20:]

    with pytest.raises(ValueError, match="live owner buffer identity"):
        decode_export_buffer_result(corrupted)


@pytest.mark.parametrize(
    "field,value",
    [
        ("importer_worker_id", -1),
        ("owner_worker_id", -1),
        ("buffer_id", 0),
        ("generation", 0),
    ],
)
def test_import_buffer_result_rejects_invalid_live_identity(field, value):
    with pytest.raises(ValueError, match="live imported buffer identity"):
        encode_import_buffer_result(_import_result(**{field: value}))
