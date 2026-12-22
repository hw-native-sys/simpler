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
    MAX_CALLABLE_REFERENCES,
    MAX_ERROR_BYTES,
    PROTOCOL_VERSION,
    REMOTE_BUFFER_ACCESS_READ,
    CallableKind,
    ControlName,
    ExportBufferResult,
    FrameHeader,
    FrameType,
    HelloPayload,
    ImportBufferResult,
    ReadyState,
    RemoteAddressSpace,
    RemoteRegistryTarget,
    decode_export_buffer_result,
    decode_frame,
    decode_register_callable_command,
    decode_remote_task_args,
    decode_task_payload,
    encode_completion,
    encode_control_reply,
    encode_export_buffer_result,
    encode_frame,
    encode_hello,
    encode_import_buffer_result,
    encode_register_callable_command,
)


def _oversized_multibyte_error_message():
    multi_byte = chr(0x20AC)
    return multi_byte * (MAX_ERROR_BYTES // len(multi_byte.encode("utf-8")) + 1)


def test_hello_rejects_earlier_protocol_versions():
    header = FrameHeader(FrameType.HELLO, 7, 2, 0)
    hello = HelloPayload(7, 2, PROTOCOL_VERSION, "", 0, ReadyState.READY)
    frame = encode_frame(header, encode_hello(hello))
    assert struct.unpack_from("<I", frame, 4) == (13,)
    assert struct.unpack_from("<I", decode_frame(frame).payload, 12) == (13,)

    for version in (7, 8, 9, 10, 11, 12):
        old_frame = bytearray(frame)
        struct.pack_into("<I", old_frame, 4, version)
        with pytest.raises(ValueError, match="unsupported frame version"):
            decode_frame(bytes(old_frame))
        with pytest.raises(ValueError, match="HELLO protocol version mismatch"):
            encode_hello(HelloPayload(7, 2, version, "", 0, ReadyState.READY))


def test_control_rejects_reserved_frame_flags():
    with pytest.raises(ValueError, match="unknown frame flags"):
        encode_frame(FrameHeader(FrameType.CONTROL, 7, 2, 1, flags=1), b"")

    frame = bytearray(encode_frame(FrameHeader(FrameType.CONTROL, 7, 2, 1), b""))
    struct.pack_into("<I", frame, 36, 1)
    with pytest.raises(ValueError, match="unknown frame flags"):
        decode_frame(bytes(frame))


def test_task_payload_decode_preserves_scope_stats_config():
    prefix = b"/tmp/remote-scope"
    config = struct.pack("<9iQ", 3, 1, 0, 0, 0, 1, 128, 1, 1, (1 << 64) - 1) + struct.pack("<I", len(prefix)) + prefix
    args = struct.pack("<IIIII", 0, 0, 0, 0, 0)
    wire = (b"\xab" * 32) + config + args

    payload = decode_task_payload(wire)

    assert payload.config.enable_chip_swimlane == 3
    assert payload.config.enable_scope_stats is True
    assert payload.config.core_swimlane_ring_size_mib == 128
    assert payload.config.calendar_pgo_mode == 1
    assert payload.config.outer_calendar_hash == (1 << 64) - 1
    assert payload.config.output_prefix == prefix.decode()

    unset_config = struct.pack("<9iQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) + struct.pack("<I", 0)
    unset_payload = decode_task_payload((b"\xcd" * 32) + unset_config + args)
    assert unset_payload.config.outer_calendar_hash is None

    bad_flag = struct.pack("<9iQ", 0, 0, 0, 0, 0, 0, 0, 0, 2, 0) + struct.pack("<I", 0)
    with pytest.raises(ValueError, match="has_outer_calendar_hash"):
        decode_task_payload((b"\xcd" * 32) + bad_flag + args)

    bad_unset_value = struct.pack("<9iQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 7) + struct.pack("<I", 0)
    with pytest.raises(ValueError, match="outer_calendar_hash"):
        decode_task_payload((b"\xcd" * 32) + bad_unset_value + args)


def test_callable_references_follow_domain_bindings_and_precede_inline_bytes():
    refs = (bytes(range(32)), b"\x19" * 32, bytes(range(32)))
    prefix = struct.pack("<IIQQI", 0, 2, 17, 0, 1) + struct.pack("<8sQQII", b"owner123", 7, 2, 0, 1)
    raw = prefix + struct.pack("<I", len(refs)) + b"".join(refs) + struct.pack("<I", 3) + b"abc"
    decoded = decode_remote_task_args(raw)
    assert decoded.scalars == (17, 0)
    assert decoded.domain_contexts[0].scalar_index == 1
    assert decoded.callable_refs == refs
    assert decoded.inline_payload == b"abc"

    with pytest.raises(ValueError, match="truncated callable reference"):
        decode_remote_task_args(prefix + struct.pack("<I", 1) + refs[0][:-1])
    with pytest.raises(ValueError, match="too many callable references"):
        decode_remote_task_args(prefix + struct.pack("<I", MAX_CALLABLE_REFERENCES + 1))


@pytest.mark.parametrize("fault", [None, "owner", "rank", "index", "placeholder"])
def test_domain_context_wire_binds_a_scalar_on_the_target(fault):
    from simpler.remote_l3_session import _materialize_task_args  # noqa: PLC0415

    owner = bytes(8) if fault == "owner" else b"owner123"
    raw = (
        struct.pack("<IIQI", 0, 1, int(fault == "placeholder"), 1)
        + struct.pack("<8sQQII", owner, 7, 2, 64 if fault == "rank" else 1, int(fault == "index"))
        + struct.pack("<II", 0, 0)
    )
    if fault is not None:
        with pytest.raises(ValueError, match="domain"):
            decode_remote_task_args(raw)
        return
    decoded = decode_remote_task_args(raw)
    binding = decoded.domain_contexts[0]
    assert (binding.owner_instance_id, binding.domain_id, binding.generation, binding.domain_rank) == (owner, 7, 2, 1)
    with pytest.raises(ValueError, match="resolver"):
        _materialize_task_args(decoded, {}, 3, mint_inline_buffer=lambda _n: pytest.fail("unexpected allocation"))
    args, inline = _materialize_task_args(
        decoded,
        {},
        3,
        mint_inline_buffer=lambda _n: pytest.fail("unexpected allocation"),
        resolve_domain_context=lambda _binding: 0x12340000,
    )
    assert args.scalar(0) == 0x12340000 and decoded.scalars == (0,) and inline == []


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
