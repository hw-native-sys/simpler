# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import os
import queue
import re
import struct
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from simpler.buffer import AddressSpace, buffer_reference, wrap_vmm_window
from simpler.comm_endpoints import (
    _ADAPTER_KIND_IDS,
    _ADAPTER_PROFILE_IDS,
    AdapterKind,
    AdapterProfile,
    AttachmentRole,
    _adapter_kind_id,
    _adapter_profile_id,
)
from simpler.global_comm_domain import (
    _ADAPTER_KIND_IDS as _DOMAIN_ADAPTER_KIND_IDS,
)
from simpler.global_comm_domain import (
    _ADAPTER_PROFILE_IDS as _DOMAIN_ADAPTER_PROFILE_IDS,
)
from simpler.global_comm_domain import (
    CTRL_GLOBAL_DOMAIN_COPY_FROM,
    CTRL_GLOBAL_DOMAIN_COPY_TO,
    CTRL_GLOBAL_DOMAIN_IMPORT,
    CTRL_GLOBAL_DOMAIN_PREPARE,
    CTRL_GLOBAL_DOMAIN_RELEASE,
    GLOBAL_DOMAIN_BUFFER_REF_BYTES,
    GLOBAL_DOMAIN_DESCRIPTOR_BYTES,
    GLOBAL_DOMAIN_MAX_ATTACHMENTS,
    GLOBAL_DOMAIN_MAX_BUFFERS,
    GLOBAL_DOMAIN_PROFILE_IDS,
    GLOBAL_DOMAIN_VERSION,
    GlobalCommInitCommand,
    GlobalDomainAttachment,
    GlobalDomainBuffer,
    GlobalDomainCommand,
    GlobalDomainCopyCommand,
    GlobalDomainDescriptor,
    GlobalDomainMember,
    GlobalDomainPhase,
    GlobalDomainReleaseCommand,
    decode_comm_init,
    decode_copy_command,
    decode_descriptor_table,
    decode_domain_buffer_refs,
    decode_domain_command,
    decode_release_command,
    encode_comm_init,
    encode_comm_init_result,
    encode_copy_command,
    encode_descriptor_table,
    encode_domain_buffer_refs,
    encode_domain_command,
    encode_release_command,
    resolve_global_comm_capability,
    validate_descriptor_table,
)
from simpler.global_comm_domain import (
    _adapter_kind_id as _domain_adapter_kind_id,
)
from simpler.global_comm_domain import (
    _adapter_profile_id as _domain_adapter_profile_id,
)
from simpler.mpi_direct_runtime import _ExecutorFrameChannel

from tests.ut.py.mpi_worker_topology import bind_region_ranks, configure_mpi_children
from tests.ut.py.test_worker.test_comm_endpoints import (
    FROZEN_ADAPTER_KIND_LE_U32,
    FROZEN_ADAPTER_KIND_U32,
    FROZEN_ADAPTER_PROFILE_LE_U32,
    FROZEN_ADAPTER_PROFILE_U32,
)


def _members() -> tuple[GlobalDomainMember, ...]:
    return (
        GlobalDomainMember(0, 0, 3, 0),
        GlobalDomainMember(1, 0, 7, 1),
    )


def _attachments() -> tuple[GlobalDomainAttachment, ...]:
    return (
        GlobalDomainAttachment(
            node_worker_id=0,
            address_space=AddressSpace.HOST,
            role=AttachmentRole.CONSUMER,
            adapter_kind=AdapterKind.OWNER_DELEGATED_COPY,
            adapter_profile=AdapterProfile.HOST_VMM_COPY,
        ),
        GlobalDomainAttachment(
            node_worker_id=0,
            address_space=AddressSpace.HOST,
            role=AttachmentRole.CONSUMER,
            adapter_kind=AdapterKind.OWNER_DELEGATED_COPY,
            adapter_profile=AdapterProfile.HOST_VMM_COPY,
        ),
        GlobalDomainAttachment(
            node_worker_id=1,
            address_space=AddressSpace.HOST,
            role=AttachmentRole.CONSUMER,
            adapter_kind=None,
            adapter_profile=None,
        ),
        GlobalDomainAttachment(
            node_worker_id=1,
            address_space=AddressSpace.HOST,
            role=AttachmentRole.CONSUMER,
            adapter_kind=None,
            adapter_profile=None,
        ),
    )


def _descriptors() -> tuple[GlobalDomainDescriptor, ...]:
    return tuple(
        GlobalDomainDescriptor(
            version=GLOBAL_DOMAIN_VERSION,
            profile_id=GLOBAL_DOMAIN_PROFILE_IDS["sim"],
            domain_rank=rank,
            rank_count=2,
            mapping_size=4096,
            handle=f"/simpler-test-{rank}".encode(),
        )
        for rank in range(2)
    )


def test_global_domain_version_matches_the_native_header():
    # The version is spelled twice -- GLOBAL_DOMAIN_VERSION here and COMM_GLOBAL_DOMAIN_VERSION in
    # the platform header -- and every decoder compares it for strict equality with no negotiation.
    # Bumping one alone is rejected by comm_hccl.cpp / comm_sim.cpp as a descriptor-version
    # mismatch, which names the descriptor rather than the edit that caused it. This pins the
    # pairing at the edit.
    header = Path(__file__).resolve().parents[3] / "src" / "common" / "platform_comm" / "comm.h"
    if not header.is_file():
        pytest.skip("platform_comm sources are not present in this installation")
    match = re.search(
        r"^#define\s+COMM_GLOBAL_DOMAIN_VERSION\s+(\d+)U?\s*$",
        header.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert match is not None, f"COMM_GLOBAL_DOMAIN_VERSION not found in {header}"
    assert int(match.group(1)) == GLOBAL_DOMAIN_VERSION


@pytest.mark.parametrize(
    ("platform", "profile"),
    (
        ("a2a3sim", "sim"),
        ("a5sim", "sim"),
        ("a2a3", "a3-fabric-v1"),
    ),
)
def test_global_comm_capability_reports_only_implemented_backends(platform, profile):
    result = resolve_global_comm_capability(platform=platform, profile=profile, local_device_count=2)

    assert result.profile == profile
    assert result.max_ranks == 64
    assert result.descriptor_bytes == GLOBAL_DOMAIN_DESCRIPTOR_BYTES
    assert result.local_device_count == 2


@pytest.mark.parametrize(
    ("platform", "profile"),
    (
        ("a2a3", "sim"),
        ("a2a3sim", "a3-fabric-v1"),
        ("a5", "sim"),
        ("a5", "a3-fabric-v1"),
    ),
)
def test_global_comm_capability_rejects_unimplemented_backends(platform, profile):
    with pytest.raises(ValueError, match="Global CommDomain is not supported"):
        resolve_global_comm_capability(platform=platform, profile=profile, local_device_count=2)


@contextmanager
def _l3_rank_controls(worker, manifest):
    """Run the production L3 command loop and correlate framed control replies by sequence."""
    from simpler import remote_l3_protocol as wire  # noqa: PLC0415
    from simpler.remote_l3_session import _run_command_loop  # noqa: PLC0415

    session = 1
    route = manifest["worker_id"]
    sequence = 0
    errors = []
    with _domain_frame_pair() as (parent, child):

        def serve():
            try:
                _run_command_loop(cast(_ExecutorFrameChannel, child), {**manifest, "session_id": session}, worker)
            except BaseException as error:
                errors.append(error)
            finally:
                child.close()

        thread = threading.Thread(target=serve)
        thread.start()
        try:
            hello = parent.receive_frame()
            assert hello.header.frame_type == wire.FrameType.HELLO

            def request(op, payload):
                nonlocal sequence
                sequence += 1
                message = struct.pack("<III", int(op), 1, len(payload)) + payload
                parent.send_frame(wire.FrameHeader(wire.FrameType.CONTROL, session, route, sequence), message)
                reply = parent.receive_frame()
                assert reply.header.frame_type == wire.FrameType.CONTROL_REPLY and reply.header.sequence == sequence
                seq, actual_op, version, err, size = struct.unpack_from("<QIIiI", reply.payload)
                assert (seq, actual_op, version) == (sequence, op, 1)
                msg = reply.payload[24 : 24 + size].decode()
                if err:
                    raise RuntimeError(msg)
                (data_len,) = struct.unpack_from("<I", reply.payload, 24 + size)
                data = reply.payload[28 + size :]
                assert len(data) == data_len
                return data

            yield request
        finally:
            parent.send_frame(wire.FrameHeader(wire.FrameType.SHUTDOWN, session, route, sequence + 1), b"")
            thread.join(5)
            assert not thread.is_alive()
            if errors:
                raise errors[0]


@contextmanager
def _domain_frame_pair():
    from simpler import remote_l3_protocol as wire  # noqa: PLC0415

    requests, replies = queue.Queue(), queue.Queue()

    class Peer:
        def __init__(self, incoming, outgoing):
            self.incoming, self.outgoing = incoming, outgoing

        def receive_frame(self):
            data = self.incoming.get(timeout=5)
            if data is None:
                raise EOFError("test frame channel closed")
            return wire.decode_frame(data)

        def send_frame(self, header, payload):
            self.outgoing.put(wire.encode_frame(header, payload))

        def close(self):
            self.outgoing.put(None)

    yield Peer(replies, requests), Peer(requests, replies)


def test_local_l3_comm_init_rejects_unsupported_capability_without_caching_topology():
    from simpler.remote_l3_protocol import ControlName  # noqa: PLC0415
    from simpler.worker import Worker  # noqa: PLC0415

    member = GlobalDomainMember(0, 0, 0, 0)
    init = GlobalCommInitCommand("cluster", "topology", "sim", 0, 1, (member,))
    prepare, _ = _local_node_domain_commands()
    with (
        Worker(level=3, num_sub_workers=0) as worker,
        _l3_rank_controls(
            worker,
            dict(
                worker_id=0,
                platform="a5",
                comm_profile="sim",
                cluster_id="cluster",
                global_device_ranks=[0],
                node_rank=0,
                node_count=1,
            ),
        ) as exchange,
    ):
        with pytest.raises(RuntimeError, match="Global CommDomain is not supported"):
            exchange(ControlName.COMM_INIT, encode_comm_init(init))
        with pytest.raises(RuntimeError, match="matching COMM_INIT"):
            exchange(
                ControlName.ALLOC_DOMAIN, encode_domain_command(replace(prepare, members=(member,), attachments=()))
            )


def test_global_domain_wire_round_trips_topology_and_descriptor_table():
    init = GlobalCommInitCommand("cluster", "topology", "sim", 0, 2, _members())
    prepare = GlobalDomainCommand(
        phase=GlobalDomainPhase.PREPARE_EXPORT,
        domain_id=11,
        generation=1,
        name="tp",
        profile="sim",
        window_size=2048,
        members=_members(),
        buffers=(GlobalDomainBuffer("payload", 128, "float32", 32, True, True),),
        attachments=_attachments(),
        owner_instance_id=b"creator1",
        retain_after_run=True,
    )
    command = GlobalDomainCommand(
        phase=GlobalDomainPhase.IMPORT,
        domain_id=11,
        generation=1,
        name="tp",
        profile="sim",
        window_size=2048,
        members=_members(),
        buffers=(GlobalDomainBuffer("payload", 128),),
        descriptors=_descriptors(),
    )

    assert decode_comm_init(encode_comm_init(init)) == init
    assert decode_domain_command(encode_domain_command(prepare)) == prepare
    assert decode_domain_command(encode_domain_command(command)) == command
    assert prepare.attachments_for_node(0) == _attachments()[:2]
    assert prepare.attachments_for_node(1) == _attachments()[2:]
    assert decode_descriptor_table(encode_descriptor_table(_descriptors())) == _descriptors()
    assert GLOBAL_DOMAIN_DESCRIPTOR_BYTES == 288
    with pytest.raises(ValueError, match="creator identity"):
        encode_domain_command(replace(prepare, owner_instance_id=b""))


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("corruption", [None, "truncated", "trailing", "backend", "generation", "count"])
def test_committed_buffer_wire_uses_native_descriptor_validation(remote, corruption):
    descriptor = buffer_reference(wrap_vmm_window(4096, 64, b"node-own", 7)).to_descriptor()
    record = (descriptor, 41 if remote else 0, 2 if remote else 0)
    encoded = encode_domain_buffer_refs((record,))
    assert len(encoded) == GLOBAL_DOMAIN_BUFFER_REF_BYTES == 104
    assert decode_domain_buffer_refs(encoded) == (record,)
    assert decode_domain_buffer_refs(encode_domain_buffer_refs(())) == ()
    wire = bytearray(encoded)
    if corruption == "truncated":
        wire = wire[:-1]
    elif corruption == "trailing":
        wire += b"x"
    elif corruption == "backend":
        wire[4] = 255
    elif corruption == "generation":
        struct.pack_into("<I", wire, 24, 0)
    elif corruption == "count":
        wire *= 4097
    if corruption:
        with pytest.raises((RuntimeError, ValueError)):
            decode_domain_buffer_refs(bytes(wire))


def test_global_domain_wire_rejects_attachments_after_prepare():
    command = GlobalDomainCommand(
        phase=GlobalDomainPhase.IMPORT,
        domain_id=11,
        generation=1,
        name="tp",
        profile="sim",
        window_size=2048,
        members=_members(),
        buffers=(),
        descriptors=_descriptors(),
        attachments=_attachments(),
    )

    with pytest.raises(ValueError, match="only carried by PREPARE_EXPORT"):
        encode_domain_command(command)


def test_global_domain_attachment_table_requires_complete_unique_receiver_rows():
    def make_command(attachments: tuple[GlobalDomainAttachment, ...]) -> GlobalDomainCommand:
        return GlobalDomainCommand(
            phase=GlobalDomainPhase.PREPARE_EXPORT,
            domain_id=11,
            generation=1,
            name="attachment-shape",
            profile="sim",
            window_size=2048,
            members=_members(),
            buffers=(),
            attachments=attachments,
        )

    incomplete = make_command(_attachments()[:-1])
    with pytest.raises(ValueError, match="complete rank rows"):
        encode_domain_command(incomplete)

    duplicate_row = make_command(_attachments()[:2] * 2)
    with pytest.raises(ValueError, match="duplicate node row"):
        encode_domain_command(duplicate_row)

    assert GLOBAL_DOMAIN_MAX_ATTACHMENTS == 64 * 64


def test_global_domain_attachment_names_every_unknown_enum_field():
    # Each of the four enum-typed fields reports which field was wrong. `address_space` and `role`
    # were already wrapped; `adapter_kind` and `adapter_profile` used to surface the raw enum
    # ValueError, which names the value but not the field it came from.
    def make_command(attachment: GlobalDomainAttachment) -> GlobalDomainCommand:
        row = (attachment, replace(attachment, adapter_kind=None, adapter_profile=None))
        return GlobalDomainCommand(
            phase=GlobalDomainPhase.PREPARE_EXPORT,
            domain_id=12,
            generation=1,
            name="attachment-enums",
            profile="sim",
            window_size=2048,
            members=_members(),
            buffers=(),
            attachments=row,
        )

    good = _attachments()[0]
    for field, bad_value in (
        ("address_space", 9),
        ("role", "NOT_A_ROLE"),
        ("adapter_kind", "NOT_A_KIND"),
        ("adapter_profile", "NOT_A_PROFILE"),
    ):
        with pytest.raises(ValueError, match=f"attachment {field} is unknown"):
            encode_domain_command(make_command(replace(good, **{field: bad_value})))

    # A None pair stays legal; only a half-set pair is rejected, and by its own message.
    with pytest.raises(ValueError, match="must be paired"):
        encode_domain_command(make_command(replace(good, adapter_profile=None)))


def test_adapter_numeric_authority_is_shared_with_comm_endpoints():
    assert _DOMAIN_ADAPTER_KIND_IDS is _ADAPTER_KIND_IDS
    assert _DOMAIN_ADAPTER_PROFILE_IDS is _ADAPTER_PROFILE_IDS
    live_kinds = {None: 0, **{kind.name: value for kind, value in _ADAPTER_KIND_IDS.items()}}
    live_profiles = {None: 0, **{profile.name: value for profile, value in _ADAPTER_PROFILE_IDS.items()}}
    assert live_kinds == FROZEN_ADAPTER_KIND_U32
    assert live_profiles == FROZEN_ADAPTER_PROFILE_U32
    for kind in AdapterKind:
        value = FROZEN_ADAPTER_KIND_U32[kind.name]
        assert _adapter_kind_id(kind) == value
        assert _domain_adapter_kind_id(kind) == value
        assert value.to_bytes(4, "little") == FROZEN_ADAPTER_KIND_LE_U32[kind.name]
    for profile in AdapterProfile:
        numbered = _ADAPTER_PROFILE_IDS.get(profile)
        if numbered is None:
            assert profile.name not in FROZEN_ADAPTER_PROFILE_U32
            with pytest.raises(ValueError, match="adapter_profile is unknown"):
                _adapter_profile_id(profile)
            with pytest.raises(ValueError, match="global domain attachment adapter_profile is unknown"):
                _domain_adapter_profile_id(profile)
            continue
        value = FROZEN_ADAPTER_PROFILE_U32[profile.name]
        assert numbered == value
        assert _adapter_profile_id(profile) == value
        assert _domain_adapter_profile_id(profile) == value
        assert value.to_bytes(4, "little") == FROZEN_ADAPTER_PROFILE_LE_U32[profile.name]


def test_release_and_copy_commands_round_trip_and_reject_a_missized_release():
    """RELEASE is the one command whose decoder has no length-delimited field to disagree on, so
    its fixed size is the whole frame check: a blob of any other length is rejected outright.
    """
    release = GlobalDomainReleaseCommand(11, 1)
    assert decode_release_command(encode_release_command(release)) == release

    copy = GlobalDomainCopyCommand(11, 1, 0, 0, 4, b"abcd")
    assert decode_copy_command(encode_copy_command(copy, include_data=True), include_data=True) == copy

    with pytest.raises(ValueError, match="release size mismatch"):
        decode_release_command(encode_release_command(release) + b"\0" * 4)


def test_global_domain_encode_rejects_too_many_buffers():
    command = GlobalDomainCommand(
        phase=GlobalDomainPhase.PREPARE_EXPORT,
        domain_id=11,
        generation=1,
        name="tp",
        profile="sim",
        window_size=GLOBAL_DOMAIN_MAX_BUFFERS + 1,
        members=_members(),
        buffers=tuple(GlobalDomainBuffer(f"payload-{index}", 1) for index in range(GLOBAL_DOMAIN_MAX_BUFFERS + 1)),
    )

    with pytest.raises(ValueError, match="buffer count exceeds maximum"):
        encode_domain_command(command)


def _failure_injection_worker(*, platform: str = "a2a3sim", profile: str = "sim", hosts=None):
    """Two remote L3 nodes under one L4.

    ``hosts`` defaults to both nodes on one host, which is what the failure-injection tests want
    (they exercise phase rollback, not topology). Endpoint capability is decided per node identity,
    so a test that cares whether two nodes are on the *same* machine passes distinct hosts.
    """
    from simpler.worker import Worker, _Lifecycle, _RunResources  # noqa: PLC0415

    hosts = ("127.0.0.1", "127.0.0.1") if hosts is None else tuple(hosts)
    worker = Worker(level=4, num_sub_workers=0)
    node_ids = configure_mpi_children(
        worker, hosts=hosts, devices=[(i,) for i in range(len(hosts))], platform=platform, profile=profile
    )
    resources = _RunResources()
    assert worker._mpi_direct_session is not None
    worker._mpi_direct_session.active = True
    worker._worker = object()
    worker._lifecycle = _Lifecycle.READY
    worker._building_run_resources = resources
    return worker, resources, node_ids


def _committed_buffer_refs(command, worker_id):
    return encode_domain_buffer_refs(
        tuple(
            (
                buffer_reference(
                    wrap_vmm_window(
                        4096,
                        spec.nbytes,
                        (worker_id + 1).to_bytes(8, "little"),
                        4096 * command.domain_id + 64 * member.domain_rank + index + 1,
                    )
                ).to_descriptor(),
                64 * member.domain_rank + index + 1,
                1,
            )
            for member in command.members
            if member.node_worker_id == worker_id
            for index, spec in enumerate(command.buffers)
        )
    )


def _install_global_domain_failure_injector(monkeypatch, worker, *, fail_phase, fail_node):
    from simpler.remote_l3_protocol import ControlName  # noqa: PLC0415

    calls = []

    def control(worker_id, control_name, payload):
        control_name = ControlName(control_name)
        if control_name is ControlName.COMM_INIT:
            init = decode_comm_init(payload)
            calls.append(("COMM_INIT", worker_id))
            return encode_comm_init_result(
                resolve_global_comm_capability(
                    platform="a2a3sim",
                    profile=init.profile,
                    local_device_count=1,
                )
            )

        assert control_name is ControlName.ALLOC_DOMAIN
        command = decode_domain_command(payload)
        calls.append((command.phase, worker_id))
        if command.phase is fail_phase and worker_id == fail_node:
            raise RuntimeError(f"injected {command.phase.name} failure")
        if command.phase is GlobalDomainPhase.COMMIT:
            return _committed_buffer_refs(command, worker_id)
        if command.phase is not GlobalDomainPhase.PREPARE_EXPORT:
            return b""
        descriptors = tuple(
            GlobalDomainDescriptor(
                version=GLOBAL_DOMAIN_VERSION,
                profile_id=GLOBAL_DOMAIN_PROFILE_IDS[command.profile],
                domain_rank=member.domain_rank,
                rank_count=len(command.members),
                mapping_size=4096,
                handle=f"/injected-{member.domain_rank}".encode(),
            )
            for member in command.members
            if member.node_worker_id == worker_id
        )
        return encode_descriptor_table(descriptors)

    monkeypatch.setattr(worker, "_global_domain_control", control)
    return calls


def _close_failure_injection_worker(worker, resources):
    worker._building_run_resources = None
    worker._live_global_domains.clear()
    resources.live_global_domains.clear()
    worker._worker = None
    worker.close()


def test_direct_global_domain_members_follow_l2_worker_ids_with_repeated_physical_device_numbers():
    from simpler.mpi_direct_topology import MpiDirectTopology  # noqa: PLC0415
    from simpler.worker import Worker  # noqa: PLC0415

    def rank(rank_id, level, worker_id, host, parent_rank, devices, global_ranks):
        return dict(
            rank=rank_id,
            level=level,
            worker_id=worker_id,
            host=host,
            parent_rank=parent_rank,
            platform="a2a3sim",
            device_ids=devices,
            global_device_ranks=global_ranks,
        )

    topology = MpiDirectTopology.from_dict(
        {
            "controller_host": "machine-a",
            "executor_ranks": [
                rank(1, 3, 1, "machine-a", 0, [], []),
                rank(2, 2, 1, "machine-a", 1, [0], [7]),
                rank(3, 3, 0, "machine-b", 0, [], []),
                rank(4, 2, 0, "machine-b", 1, [0], [4]),
                rank(5, 2, 0, "machine-b", 3, [2], [9]),
            ],
        }
    )
    with Worker(level=4, num_sub_workers=0) as worker:
        worker._configure_mpi_direct(topology, 97, object())
        nodes = worker._resolved_global_nodes()
        assert (nodes[0].node_rank, nodes[0].node_count, nodes[0].device_ids, nodes[0].global_device_ranks) == (
            0,
            2,
            (2,),
            (9,),
        )
        assert (nodes[1].node_rank, nodes[1].node_count, nodes[1].device_ids, nodes[1].global_device_ranks) == (
            1,
            2,
            (0, 0),
            (4, 7),
        )


@pytest.mark.parametrize(
    "fail_phase",
    (
        GlobalDomainPhase.PREPARE_EXPORT,
        GlobalDomainPhase.IMPORT,
        GlobalDomainPhase.COMMIT,
    ),
)
def test_global_domain_transaction_aborts_all_prepared_nodes_after_phase_failure(monkeypatch, fail_phase):
    from simpler.task_interface import CommBufferSpec  # noqa: PLC0415

    worker, resources, node_ids = _failure_injection_worker()
    calls = _install_global_domain_failure_injector(
        monkeypatch,
        worker,
        fail_phase=fail_phase,
        fail_node=node_ids[1],
    )
    try:
        with pytest.raises(RuntimeError, match=f"injected {fail_phase.name} failure"):
            worker._allocate_global_domain(
                name="failure-injection",
                members=((node_ids[0], 0), (node_ids[1], 0)),
                window_size=4096,
                buffers=[CommBufferSpec("payload", "uint8", 4096, 4096)],
                retain_after_run=False,
            )

        abort_nodes = [node_id for phase, node_id in calls if phase is GlobalDomainPhase.ABORT]
        assert abort_nodes == list(node_ids)
        assert worker._live_global_domains == {}
        assert resources.live_global_domains == {}
    finally:
        _close_failure_injection_worker(worker, resources)


@pytest.mark.parametrize("corruption", ["missing", "truncated", "locator", "identity", "extent", "path", "backend"])
def test_invalid_commit_records_abort_without_publishing(monkeypatch, corruption):
    from simpler.buffer import BackendKind  # noqa: PLC0415
    from simpler.remote_l3_protocol import ControlName  # noqa: PLC0415
    from simpler.task_interface import CommBufferSpec  # noqa: PLC0415

    worker, resources, nodes = _failure_injection_worker()
    calls = _install_global_domain_failure_injector(monkeypatch, worker, fail_phase=None, fail_node=-1)
    original = worker._global_domain_control
    identity = []

    def control(node, name, payload):
        reply = original(node, name, payload)
        if name != ControlName.ALLOC_DOMAIN or decode_domain_command(payload).phase is not GlobalDomainPhase.COMMIT:
            return reply
        descriptor, reference_id, generation = decode_domain_buffer_refs(reply)[0]
        identity.append(descriptor.identity)
        if corruption == "missing":
            return b""
        if corruption == "truncated":
            return reply[:-1]
        changes = {
            "identity": {"identity": identity[0]},
            "extent": {"nbytes": 128},
            "path": {"owner_worker_path_id": 1},
            "backend": {"backend_kind": BackendKind.VMM_WINDOW, "body": bytes(8)},
        }
        return encode_domain_buffer_refs(
            (
                (
                    replace(buffer_reference(descriptor), **changes.get(corruption, {})).to_descriptor(),
                    0 if corruption == "locator" else reference_id,
                    generation,
                ),
            )
        )

    monkeypatch.setattr(worker, "_global_domain_control", control)
    try:
        with pytest.raises((RuntimeError, ValueError)):
            worker._allocate_global_domain(
                name="invalid",
                members=tuple((node, 0) for node in nodes),
                window_size=4096,
                buffers=[CommBufferSpec("payload", "uint8", 32, 64)],
                retain_after_run=False,
            )
        assert [node for phase, node in calls if phase is GlobalDomainPhase.ABORT] == list(nodes)
        assert worker._live_global_domains == resources.live_global_domains == {} and len(worker._child_alloc) == 0
    finally:
        _close_failure_injection_worker(worker, resources)


@pytest.mark.parametrize("fault", ["handle", "ref", "member", "registration"])
def test_post_commit_publication_failure_aborts_all_members(monkeypatch, fault):
    import simpler.worker as worker_mod  # noqa: PLC0415
    from simpler.task_interface import CommBufferSpec  # noqa: PLC0415

    worker, resources, nodes = _failure_injection_worker()
    calls = _install_global_domain_failure_injector(monkeypatch, worker, fail_phase=None, fail_node=-1)

    def fail(*_args, **_kwargs):
        raise RuntimeError("publication interrupted")

    original = worker_mod.replace

    def project(member, **changes):
        if isinstance(member, GlobalDomainMember) and "buffers" in changes:
            fail()
        return original(member, **changes)

    register = worker._record_device_alloc

    def fail_registration(*args, **kwargs):
        register(*args, **kwargs)
        fail()

    if fault == "member":
        monkeypatch.setattr(worker_mod, "replace", project)
    elif fault == "registration":
        monkeypatch.setattr(worker, "_record_device_alloc", fail_registration)
    else:
        monkeypatch.setattr(worker_mod, "CommDomainHandle" if fault == "handle" else "CommDomainRef", fail)
    try:
        with pytest.raises(RuntimeError, match="publication interrupted"):
            worker._allocate_global_domain(
                name="unpublished",
                members=tuple((node, 0) for node in nodes),
                window_size=4096,
                buffers=[CommBufferSpec("payload", "uint8", 32, 64)],
                retain_after_run=True,
            )
        assert [node for phase, node in calls if phase is GlobalDomainPhase.COMMIT] == list(nodes)
        assert [node for phase, node in calls if phase is GlobalDomainPhase.ABORT] == list(nodes)
        assert worker._live_global_domains == resources.live_global_domains == {} and len(worker._child_alloc) == 0
    finally:
        _close_failure_injection_worker(worker, resources)


def test_allocate_global_domain_builds_one_attachment_row_per_receiver_node(monkeypatch):
    from simpler.remote_l3_protocol import ControlName  # noqa: PLC0415
    from simpler.task_interface import CommBufferSpec  # noqa: PLC0415

    worker, resources, node_ids = _failure_injection_worker()
    commands = []
    calls = _install_global_domain_failure_injector(
        monkeypatch,
        worker,
        fail_phase=None,
        fail_node=-1,
    )
    original_control = worker._global_domain_control

    def capture_control(worker_id, control_name, payload):
        if ControlName(control_name) is ControlName.ALLOC_DOMAIN:
            commands.append(decode_domain_command(payload))
        return original_control(worker_id, control_name, payload)

    monkeypatch.setattr(worker, "_global_domain_control", capture_control)
    try:
        handle = worker._allocate_global_domain(
            name="attachment-matrix",
            members=((node_ids[0], 0), (node_ids[1], 0)),
            window_size=4096,
            buffers=[CommBufferSpec("payload", "uint8", 4096, 4096)],
            retain_after_run=False,
        )

        assert len(handle.attachments) == len(node_ids) * len(handle.members)
        for node_worker_id in node_ids:
            row = tuple(attachment for attachment in handle.attachments if attachment.node_worker_id == node_worker_id)
            assert len(row) == len(handle.members)
            assert all(attachment.address_space is AddressSpace.HOST for attachment in row)
        domain_commands = [command for command in commands if command.phase is not GlobalDomainPhase.ABORT]
        assert domain_commands
        prepare_commands = [command for command in domain_commands if command.phase is GlobalDomainPhase.PREPARE_EXPORT]
        later_commands = [
            command for command in domain_commands if command.phase is not GlobalDomainPhase.PREPARE_EXPORT
        ]
        assert prepare_commands
        assert all(command.attachments == handle.attachments for command in prepare_commands)
        assert all(not command.attachments for command in later_commands)
        assert calls
    finally:
        _close_failure_injection_worker(worker, resources)


def _attachment_matrix_for_hosts(monkeypatch, hosts):
    """Allocate one two-rank domain across ``hosts`` and return (node_ids, handle.attachments)."""
    from simpler.task_interface import CommBufferSpec  # noqa: PLC0415

    worker, resources, node_ids = _failure_injection_worker(hosts=hosts)
    _install_global_domain_failure_injector(monkeypatch, worker, fail_phase=None, fail_node=-1)
    try:
        handle = worker._allocate_global_domain(
            name="attachment-adapters",
            members=((node_ids[0], 0), (node_ids[1], 0)),
            window_size=4096,
            buffers=[CommBufferSpec("payload", "uint8", 4096, 4096)],
            retain_after_run=False,
        )
        return node_ids, handle.attachments
    finally:
        _close_failure_injection_worker(worker, resources)


def test_attachment_adapters_come_from_the_endpoint_planner_per_pair(monkeypatch):
    # The matrix is per (receiver node, rank) because the answer differs per pair, which is the
    # whole reason a row cannot collapse to one entry per host. Two nodes on one machine reach
    # every rank window the same way; two nodes on different machines reach only their own.
    same_ids, same_host = _attachment_matrix_for_hosts(monkeypatch, ("127.0.0.1", "127.0.0.1"))
    cross_ids, cross_host = _attachment_matrix_for_hosts(monkeypatch, ("10.0.0.1", "10.0.0.2"))

    assert len(same_host) == 4
    assert all(attachment.adapter_kind is AdapterKind.OWNER_DELEGATED_COPY for attachment in same_host)
    assert all(attachment.adapter_profile is AdapterProfile.HOST_VMM_COPY for attachment in same_host)

    # Cross-machine: the diagonal (a node reaching the rank it owns) resolves; the off-diagonal
    # does not, and is carried as an adapter-less host consumer rather than as a usable mapping.
    assert len(cross_host) == 4
    resolved = {index for index, attachment in enumerate(cross_host) if attachment.adapter_kind is not None}
    assert resolved == {0, 3}, cross_host
    for index in (1, 2):
        assert cross_host[index].adapter_kind is None
        assert cross_host[index].adapter_profile is None
    # An adapter-less row is still a complete, HOST-consumer record on both topologies.
    for row in (same_host, cross_host):
        assert all(attachment.address_space is AddressSpace.HOST for attachment in row)
        assert all(attachment.role is AttachmentRole.CONSUMER for attachment in row)
    assert same_ids == cross_ids


def test_attachment_adapter_pair_survives_a_wire_round_trip_with_and_without_an_adapter(monkeypatch):
    # The None adapter has to survive encode/decode as None, not as a zero-valued enumerator:
    # the wire reserves id 0 for "no adapter", and only a round trip proves the two directions
    # agree on that.
    _node_ids, cross_host = _attachment_matrix_for_hosts(monkeypatch, ("10.0.0.1", "10.0.0.2"))
    assert any(attachment.adapter_kind is None for attachment in cross_host)
    assert any(attachment.adapter_kind is not None for attachment in cross_host)

    command = GlobalDomainCommand(
        phase=GlobalDomainPhase.PREPARE_EXPORT,
        domain_id=7,
        generation=1,
        name="round-trip",
        profile="sim",
        window_size=4096,
        members=_members(),
        buffers=(GlobalDomainBuffer("payload", 4096),),
        attachments=cross_host,
    )
    assert decode_domain_command(encode_domain_command(command)).attachments == cross_host


def test_global_domain_abort_failure_preserves_primary_error_and_poisons_admission(monkeypatch):
    from simpler.remote_l3_protocol import ControlName  # noqa: PLC0415
    from simpler.task_interface import CommBufferSpec  # noqa: PLC0415

    worker, resources, node_ids = _failure_injection_worker()
    calls = _install_global_domain_failure_injector(
        monkeypatch,
        worker,
        fail_phase=GlobalDomainPhase.IMPORT,
        fail_node=node_ids[1],
    )
    original_control = worker._global_domain_control

    def fail_first_abort(worker_id, control_name, payload):
        if ControlName(control_name) is ControlName.ALLOC_DOMAIN:
            command = decode_domain_command(payload)
            if command.phase is GlobalDomainPhase.ABORT and worker_id == node_ids[0]:
                calls.append((command.phase, worker_id))
                raise RuntimeError("injected ABORT failure")
        return original_control(worker_id, control_name, payload)

    monkeypatch.setattr(worker, "_global_domain_control", fail_first_abort)
    try:
        with pytest.raises(RuntimeError, match="injected IMPORT failure"):
            worker._allocate_global_domain(
                name="abort-failure-injection",
                members=((node_ids[0], 0), (node_ids[1], 0)),
                window_size=4096,
                buffers=[CommBufferSpec("payload", "uint8", 4096, 4096)],
                retain_after_run=False,
            )

        abort_nodes = [node_id for phase, node_id in calls if phase is GlobalDomainPhase.ABORT]
        assert abort_nodes == list(node_ids)
        # A failed ABORT leg leaves backend windows that nothing tracks: the
        # domain is never registered, so no run fence and no close() sweep can
        # reach it. Refusing further work is the only remaining boundary.
        leaked = worker._ordered_cleanup_error
        assert leaked is not None
        assert "abort-failure-injection" in str(leaked)
        assert f"node worker {node_ids[0]}" in str(leaked)
        assert isinstance(leaked.__cause__, RuntimeError)
        assert "injected ABORT failure" in str(leaked.__cause__)
        assert worker._live_global_domains == {}
        assert resources.live_global_domains == {}
    finally:
        _close_failure_injection_worker(worker, resources)


def test_mixed_local_remote_import_failure_rolls_back_local_node(monkeypatch):
    from simpler.remote_l3_protocol import ControlName  # noqa: PLC0415
    from simpler.task_interface import CommBufferSpec  # noqa: PLC0415
    from simpler.worker import Worker, _RunResources  # noqa: PLC0415

    released_local_workers = []

    class FakeLocalChip:
        def remote_resource_control(self, worker_id, control, payload):
            if control == ControlName.COMM_INIT:
                command = decode_comm_init(payload)
                return encode_comm_init_result(
                    resolve_global_comm_capability(platform="a2a3sim", profile=command.profile, local_device_count=1)
                )
            if control == ControlName.RELEASE_DOMAIN:
                released_local_workers.append(worker_id)
                return b""
            command = decode_domain_command(payload)
            if command.phase == GlobalDomainPhase.PREPARE_EXPORT:
                return encode_descriptor_table(
                    (
                        GlobalDomainDescriptor(
                            version=GLOBAL_DOMAIN_VERSION,
                            profile_id=GLOBAL_DOMAIN_PROFILE_IDS[command.profile],
                            domain_rank=0,
                            rank_count=2,
                            mapping_size=4096,
                            handle=b"/mixed-local",
                        ),
                    )
                )
            assert command.phase == GlobalDomainPhase.IMPORT
            return b""

    parent = Worker(level=4, num_sub_workers=0)
    local = Worker(level=3, num_sub_workers=0, platform="a2a3sim")
    bind_region_ranks(local, [0])
    local_node_id, remote_node_id = configure_mpi_children(parent, hosts=("localhost", "peer"), devices=((0,), (0,)))
    assert parent._mpi_direct_session is not None
    parent._mpi_direct_session.active = True
    resources = _RunResources()
    parent._worker = object()
    parent._building_run_resources = resources
    local._worker = FakeLocalChip()
    local_runtime = parent._resolved_global_nodes()[local_node_id]
    local_rank = _l3_rank_controls(
        local,
        dict(
            worker_id=local_node_id,
            node_rank=local_runtime.node_rank,
            node_count=local_runtime.node_count,
            global_device_ranks=local_runtime.global_device_ranks,
            cluster_id=local_runtime.cluster_id,
            platform=local_runtime.platform,
            comm_profile=local_runtime.comm_profile,
        ),
    )
    calls = []

    def control(worker_id, control_name, payload):
        control_name = ControlName(control_name)
        if worker_id == local_node_id:
            event = decode_domain_command(payload).phase if control_name is ControlName.ALLOC_DOMAIN else control_name
            calls.append(("local", event))
            return local_exchange(control_name, payload)

        assert worker_id == remote_node_id
        if control_name is ControlName.COMM_INIT:
            command = decode_comm_init(payload)
            calls.append(("remote", control_name))
            return encode_comm_init_result(
                resolve_global_comm_capability(
                    platform="a2a3sim",
                    profile=command.profile,
                    local_device_count=1,
                )
            )

        command = decode_domain_command(payload)
        calls.append(("remote", command.phase))
        if command.phase is GlobalDomainPhase.PREPARE_EXPORT:
            descriptor = GlobalDomainDescriptor(
                version=GLOBAL_DOMAIN_VERSION,
                profile_id=GLOBAL_DOMAIN_PROFILE_IDS[command.profile],
                domain_rank=1,
                rank_count=2,
                mapping_size=4096,
                handle=b"/mixed-remote",
            )
            return encode_descriptor_table((descriptor,))
        if command.phase is GlobalDomainPhase.IMPORT:
            raise RuntimeError("remote import failed")
        return b""

    with local_rank as local_exchange:
        monkeypatch.setattr(parent, "_global_domain_control", control)
        try:
            with pytest.raises(RuntimeError, match="remote import failed"):
                parent._allocate_global_domain(
                    name="mixed-rollback",
                    members=((local_node_id, 0), (remote_node_id, 0)),
                    window_size=4096,
                    buffers=[CommBufferSpec("payload", "uint8", 64, 64)],
                    retain_after_run=False,
                )

            assert released_local_workers == [0]
            assert local._global_node_domains == {}
            assert ("local", GlobalDomainPhase.ABORT) in calls
            assert ("remote", GlobalDomainPhase.ABORT) in calls
            assert parent._live_global_domains == {}
            assert resources.live_global_domains == {}
        finally:
            parent._building_run_resources = None
            parent._worker = None
            local._global_node_domains.clear()
            local._worker = None
            parent.close()


def test_allocate_global_domain_rejects_unsupported_capability_before_control(monkeypatch):
    from simpler.task_interface import CommBufferSpec  # noqa: PLC0415

    worker, resources, node_ids = _failure_injection_worker(platform="a5", profile="sim")
    calls = []
    monkeypatch.setattr(worker, "_global_domain_control", lambda *args: calls.append(args))
    try:
        with pytest.raises(ValueError, match="Global CommDomain is not supported"):
            worker._allocate_global_domain(
                name="unsupported",
                members=((node_ids[0], 0), (node_ids[1], 0)),
                window_size=4096,
                buffers=[CommBufferSpec("payload", "uint8", 4096, 4096)],
                retain_after_run=False,
            )

        assert calls == []
        assert worker._live_global_domains == {}
        assert resources.live_global_domains == {}
    finally:
        _close_failure_injection_worker(worker, resources)


def test_global_domain_descriptor_table_rejects_different_mapping_sizes():
    descriptors = list(_descriptors())
    descriptors[1] = GlobalDomainDescriptor(
        version=GLOBAL_DOMAIN_VERSION,
        profile_id=GLOBAL_DOMAIN_PROFILE_IDS["sim"],
        domain_rank=1,
        rank_count=2,
        mapping_size=8192,
        handle=b"/simpler-test-1",
    )

    with pytest.raises(ValueError, match="mapping sizes differ"):
        validate_descriptor_table(tuple(descriptors), rank_count=2, profile="sim")


def test_global_domain_release_stays_released_after_callback_failure():
    from simpler.task_interface import GlobalCommDomainHandle  # noqa: PLC0415

    attempts = 0

    def release_fn(_handle):
        nonlocal attempts
        attempts += 1
        raise RuntimeError("release failure")

    handle = GlobalCommDomainHandle(
        name="retry",
        members=(),
        buffers=(),
        domain_id=17,
        generation=1,
        mapping_size=4096,
        retain_after_run=False,
        _release_fn=release_fn,
    )

    with pytest.raises(RuntimeError, match="release failure"):
        handle.release()

    assert handle.released
    handle.release()
    assert attempts == 1


def test_old_global_domain_release_does_not_remove_same_name_replacement():
    from simpler.task_interface import GlobalCommDomainHandle  # noqa: PLC0415
    from simpler.worker import Worker, _RunResources  # noqa: PLC0415

    worker = Worker(level=4, num_sub_workers=0)
    resources = _RunResources()

    def make_handle(domain_id: int) -> GlobalCommDomainHandle:
        return GlobalCommDomainHandle(
            name="reuse",
            members=(),
            buffers=(),
            domain_id=domain_id,
            generation=1,
            mapping_size=4096,
            retain_after_run=False,
            _release_fn=lambda released: worker._release_global_domain_handle(released, resources),
        )

    first = make_handle(17)
    second = make_handle(18)
    worker._worker = object()
    worker._building_run_resources = resources
    worker._live_global_domains[first.name] = first
    resources.live_global_domains[first.name] = first
    try:
        first.release()
        worker._live_global_domains[second.name] = second
        resources.live_global_domains[second.name] = second

        worker._execute_pending_global_domain_releases(resources)

        assert first.freed
        assert worker._live_global_domains[second.name] is second
        assert resources.live_global_domains[second.name] is second
    finally:
        worker._building_run_resources = None
        worker._live_global_domains.clear()
        resources.live_global_domains.clear()
        worker._worker = None
        worker.close()


def test_global_domain_backend_release_failure_is_terminal(monkeypatch):
    from simpler.task_interface import GlobalCommDomainHandle  # noqa: PLC0415
    from simpler.worker import Worker, _RunResources  # noqa: PLC0415

    attempts = 0
    worker = Worker(level=4, num_sub_workers=0)
    worker._worker = object()
    resources = _RunResources()

    def fail_control(_worker_id, _control_name, _payload):
        nonlocal attempts
        attempts += 1
        raise RuntimeError("partial backend release")

    monkeypatch.setattr(worker, "_global_domain_control", fail_control)
    handle = GlobalCommDomainHandle(
        name="terminal",
        members=(_members()[0],),
        buffers=(),
        domain_id=19,
        generation=1,
        mapping_size=4096,
        retain_after_run=False,
        _release_fn=lambda released: worker._release_global_domain_handle(released, resources),
    )
    try:
        with pytest.raises(RuntimeError, match="partial backend release"):
            worker._free_global_domain_after_fence(handle)
        with pytest.raises(RuntimeError, match="partial backend release"):
            worker._free_global_domain_after_fence(handle)

        assert attempts == 1
        assert not handle.freed
        assert not worker._cleanup_journal.empty
        error = worker._cleanup_journal.drive_kinds({"domain-retirement"})
        assert isinstance(error, RuntimeError) and "unconfirmed" in str(error) and not handle.freed
    finally:
        worker._worker = None
        with pytest.raises(RuntimeError, match="unconfirmed"):
            worker.close()
        assert not handle.freed and not worker._cleanup_journal.empty


def test_global_domain_release_uses_allocation_run_after_graph_build(monkeypatch):
    from simpler.remote_l3_protocol import ControlName  # noqa: PLC0415
    from simpler.task_interface import CommBufferSpec  # noqa: PLC0415

    worker, resources, node_ids = _failure_injection_worker()
    _install_global_domain_failure_injector(
        monkeypatch,
        worker,
        fail_phase=None,
        fail_node=-1,
    )
    try:
        handle = worker._allocate_global_domain(
            name="run-owned-release",
            members=((node_ids[0], 0), (node_ids[1], 0)),
            window_size=4096,
            buffers=[CommBufferSpec("payload", "uint8", 4096, 4096)],
            retain_after_run=True,
        )
        release_nodes = []

        def release_control(worker_id, control_name, _payload):
            assert ControlName(control_name) is ControlName.RELEASE_DOMAIN
            release_nodes.append(worker_id)
            return b""

        monkeypatch.setattr(worker, "_global_domain_control", release_control)
        worker._building_run_resources = None
        handle.release()

        assert resources.pending_release_global_domains == [handle]
        assert release_nodes == []
        assert not handle.freed

        worker._execute_pending_global_domain_releases(resources)
        assert release_nodes == list(node_ids)
        assert resources.pending_release_global_domains == []
        assert handle.freed
    finally:
        _close_failure_injection_worker(worker, resources)


def _local_node_domain_commands():
    members = (
        GlobalDomainMember(0, 0, 0, 0),
        GlobalDomainMember(0, 1, 1, 1),
    )
    descriptors = tuple(
        GlobalDomainDescriptor(
            version=GLOBAL_DOMAIN_VERSION,
            profile_id=GLOBAL_DOMAIN_PROFILE_IDS["sim"],
            domain_rank=rank,
            rank_count=2,
            mapping_size=4096,
            handle=f"/local-node-{rank}".encode(),
        )
        for rank in range(2)
    )
    common = {
        "domain_id": 29,
        "generation": 3,
        "name": "local-node",
        "profile": "sim",
        "window_size": 4096,
        "members": members,
        "buffers": (GlobalDomainBuffer("payload", 64),),
    }
    prepare = GlobalDomainCommand(phase=GlobalDomainPhase.PREPARE_EXPORT, attachments=_attachments()[:2], **common)
    imported = GlobalDomainCommand(phase=GlobalDomainPhase.IMPORT, descriptors=descriptors, **common)
    return prepare, imported


def test_local_chip_submission_rejects_an_unresolved_remote_domain_context():
    from simpler.task_interface import TaskArgs, _RemoteDomainContext, _snapshot_local_task_args  # noqa: PLC0415

    args = TaskArgs()
    args.add_scalar(_RemoteDomainContext(7, 29, 3, 1))
    with pytest.raises(ValueError, match="owning chip executor"):
        _snapshot_local_task_args(args)
    args.clear()
    args.add_scalar(0)
    assert _snapshot_local_task_args(args).scalar(0) == 0


def test_domain_scalar_wire_resolves_only_the_committed_owning_chip():
    from simpler.remote_l3_protocol import decode_remote_task_args  # noqa: PLC0415
    from simpler.remote_l3_session import _materialize_task_args  # noqa: PLC0415
    from simpler.task_interface import ChipDomainContext  # noqa: PLC0415
    from simpler.worker import Worker, _GlobalNodeDomainState  # noqa: PLC0415

    owner = 7
    _, imported = _local_node_domain_commands()
    command = replace(imported, owner_instance_id=owner.to_bytes(8, "little"))
    context = ChipDomainContext("local-node", 1, 2, 0x1234, 0x2000, 4096, {})
    with Worker(level=2, device_id=0) as worker:
        worker._global_chip_member = (0, 1, 1)
        state = _GlobalNodeDomainState(command=command, contexts={1: context}, phase=GlobalDomainPhase.COMMIT)
        worker._global_node_domains[command.domain_id] = state
        try:

            def wire(owner_id, generation, rank):
                # The task carries a literal and a zero slot followed by a typed reference.
                return struct.pack(
                    "<IIQQIIQQQIII", 0, 2, 99, 0, 1, 1, owner_id, command.domain_id, generation, rank, 0, 0
                )

            def decode(payload):
                args = decode_remote_task_args(payload)
                result, _buffers = _materialize_task_args(
                    args,
                    {},
                    1,
                    mint_inline_buffer=lambda n: pytest.fail("unexpected inline buffer"),
                    resolve_context=worker._resolve_global_domain_scalar,
                )
                return tuple(result.scalar(i) for i in range(result.scalar_count()))

            assert decode(wire(owner, command.generation, 1)) == (99, context.device_ctx)
            with pytest.raises(ValueError, match="another chip"):
                decode(wire(owner, command.generation, 0))
            with pytest.raises(ValueError, match="committed domain"):
                decode(wire(owner, command.generation + 1, 1))
            with pytest.raises(ValueError, match="committed domain"):
                decode(wire(owner + 1, command.generation, 1))
            state.phase = GlobalDomainPhase.ABORT
            with pytest.raises(ValueError, match="committed domain"):
                decode(wire(owner, command.generation, 1))
        finally:
            worker._global_node_domains.clear()


def test_node_import_failure_rolls_back_partial_local_ranks_and_uses_configured_timeout():
    from simpler.worker import (  # noqa: PLC0415
        Worker,
        _GlobalNodeDomainState,
    )

    prepare, imported = _local_node_domain_commands()
    release_workers = []
    timeouts = []

    from simpler.remote_l3_protocol import ControlName  # noqa: PLC0415

    class FakeNativeWorker:
        def add_remote_l3_mpi(self, worker_id, session, profile, hub, startup, timeout, level):
            timeouts.append((worker_id, timeout))
            return 0, 1, 1

        def remote_resource_control(self, worker_id, control, payload):
            if control == ControlName.ALLOC_DOMAIN:
                assert decode_domain_command(payload).phase is GlobalDomainPhase.IMPORT
                if worker_id == 1:
                    raise RuntimeError("second local import failed")
                return b""
            assert control == ControlName.RELEASE_DOMAIN
            release_workers.append(worker_id)
            return b""

    worker = Worker(level=3, remote_session_timeout_s=7.25)
    bind_region_ranks(worker, [0, 1])
    worker._worker = FakeNativeWorker()
    worker._activate_mpi_direct_workers(time.monotonic() + 30)
    state = _GlobalNodeDomainState(command=prepare)
    state.prepared_domain_ranks.update((0, 1))
    worker._global_node_domains[prepare.domain_id] = state
    try:
        with pytest.raises(RuntimeError, match="second local import failed"):
            worker._import_global_domain_node(imported, 0)

        assert release_workers == [0, 1]
        assert worker._global_node_domains == {}
        assert timeouts == [(0, 7.25), (1, 7.25)]
    finally:
        worker._global_node_domains.clear()
        worker._worker = None
        worker.close()


@pytest.mark.parametrize("corruption", [None, "missing", "wrong_chip", "descriptor"])
@pytest.mark.parametrize("chip", [0, 1])
def test_node_import_reuses_prepared_attachment_row_for_view(corruption, chip, monkeypatch):
    from simpler.worker import (  # noqa: PLC0415
        CTRL_GLOBAL_DOMAIN_IMPORT,
        CTRL_GLOBAL_DOMAIN_RELEASE,
        LOCAL_DOMAIN_MAGIC,
        LOCAL_IMPORT_REPLY,
        Worker,
        _GlobalNodeDomainState,
    )

    prepare, imported = _local_node_domain_commands()
    imports = []

    def leaf_control(worker_id, operation, payload):
        if operation == CTRL_GLOBAL_DOMAIN_IMPORT:
            imports.append(worker_id)
            return LOCAL_IMPORT_REPLY.pack(
                LOCAL_DOMAIN_MAGIC,
                GLOBAL_DOMAIN_VERSION,
                imported.domain_id,
                imported.generation,
                0x1000,
                0x2000,
                4096,
            )
        assert operation == CTRL_GLOBAL_DOMAIN_RELEASE
        return b""

    worker = Worker(level=2, device_id=chip, _mpi_job_rank=True)
    worker._global_chip_member = (0, chip, chip)
    monkeypatch.setattr(worker, "_chip_domain_control", leaf_control)
    worker._global_node_domains[prepare.domain_id] = _GlobalNodeDomainState(command=prepare)
    commit = GlobalDomainCommand(
        phase=GlobalDomainPhase.COMMIT,
        domain_id=imported.domain_id,
        generation=imported.generation,
        name=imported.name,
        profile=imported.profile,
        window_size=imported.window_size,
        members=imported.members,
        buffers=imported.buffers,
        descriptors=imported.descriptors,
    )
    try:
        worker._import_global_domain_node(imported, 0)
        state = worker._global_node_domains[prepare.domain_id]
        assert state.command.attachments == prepare.attachments
        assert state.view is not None
        assert state.view.attachments == prepare.attachments_for_node(0)

        identities = (state.contexts[chip].buffers["payload"].identity,)
        if corruption:
            first = state.contexts[chip].buffers["payload"]
            snapshot = worker._child_alloc.get(first.identity)
            assert snapshot is not None
            if corruption == "missing":
                worker._child_alloc.revoke(first.identity)
            else:
                changes = {"owner_worker_id": 1} if corruption == "wrong_chip" else {"nbytes": snapshot.nbytes + 64}
                worker._child_alloc.register(replace(snapshot, **changes))
            with pytest.raises(ValueError, match="registered backing"):
                worker._commit_global_domain_node(commit)
            assert state.phase is GlobalDomainPhase.IMPORT and not state.view.committed
            worker._child_alloc.register(snapshot)
        backings = worker._commit_global_domain_node(commit)
        assert state.view.committed
        worker._import_global_domain_node(imported, 0)
        assert worker._commit_global_domain_node(commit) == backings
        assert tuple(backing.identity for backing in backings) == identities and imports == [chip]
        assert all(backing is worker._child_alloc.get(backing.identity) for backing in backings)
        with pytest.raises(RuntimeError, match="descriptor table"):
            worker._import_global_domain_node(
                replace(
                    imported, descriptors=(replace(imported.descriptors[0], handle=b"changed"), imported.descriptors[1])
                ),
                0,
            )
    finally:
        worker._release_global_domain_node(GlobalDomainReleaseCommand(prepare.domain_id, prepare.generation))
        worker._worker = None
        worker.close()


def test_node_release_invalidates_committed_view_before_partial_fanout_failure():
    from simpler.task_interface import (  # noqa: PLC0415
        ChipDomainContext,
        CommDomainHandle,
        CommDomainRef,
        GlobalCommDomainView,
    )
    from simpler.worker import (  # noqa: PLC0415
        Worker,
        _GlobalNodeDomainState,
        _Lifecycle,
    )

    prepare, imported = _local_node_domain_commands()
    imported = replace(imported, owner_instance_id=b"creator1")
    timeouts = []

    class FakeNativeWorker:
        fail_second = True

        def add_remote_l3_mpi(self, worker_id, session, profile, hub, startup, timeout, level):
            timeouts.append((worker_id, timeout))
            return 0, 1, 1

        def remote_resource_control(self, worker_id, control, payload):
            from simpler.remote_l3_protocol import ControlName  # noqa: PLC0415

            assert control == ControlName.RELEASE_DOMAIN
            assert decode_release_command(payload).domain_id == prepare.domain_id
            if self.fail_second and worker_id == 1:
                raise RuntimeError("partial release failed")
            return b""

    native = FakeNativeWorker()
    worker = Worker(level=3, remote_session_timeout_s=6.5)
    bind_region_ranks(worker, [0, 1])
    worker._worker = native
    worker._activate_mpi_direct_workers(time.monotonic() + 30)
    worker._lifecycle = _Lifecycle.READY
    view = GlobalCommDomainView(
        name=imported.name,
        members=imported.members,
        contexts={},
        domain_id=imported.domain_id,
        generation=imported.generation,
        mapping_size=4096,
    )
    view._committed = True
    state = _GlobalNodeDomainState(
        command=imported,
        prepared_domain_ranks={0, 1},
        view=view,
        phase=GlobalDomainPhase.COMMIT,
    )
    worker._global_node_domains[imported.domain_id] = state
    try:
        ref = CommDomainRef(b"creator1", imported.domain_id, imported.generation)
        borrowed = worker._get_domain(ref)
        assert borrowed.borrowed and worker._get_domain(ref) is borrowed
        local = ChipDomainContext("tp", 0, 2, 1, 4096, 4096, {})
        aliased = CommDomainHandle(
            name="tp",
            contexts={0: local},
            _release_fn=None,
            members=(GlobalDomainMember(0, 0, 0, 0), GlobalDomainMember(1, 0, 1, 1)),
        )
        assert aliased.local_context(0) is local
        with pytest.raises(KeyError, match="not mapped"):
            aliased.local_context(1)
        for operation in (borrowed.release, borrowed.__enter__):
            with pytest.raises(RuntimeError, match="borrowed"):
                operation()
        with pytest.raises(RuntimeError, match="partial release failed"):
            worker._release_global_domain_node(GlobalDomainReleaseCommand(imported.domain_id, imported.generation))

        assert state.phase is GlobalDomainPhase.ABORT
        assert not view.committed
        assert borrowed.released and not borrowed.freed
        with pytest.raises(KeyError):
            worker._get_domain(ref)
        with pytest.raises(RuntimeError, match="released"):
            borrowed.member(0)
        with pytest.raises(KeyError, match="not committed"):
            worker._get_global_domain(imported.domain_id)
        with pytest.raises(RuntimeError, match="not committed"):
            view[0]

        native.fail_second = False
        worker._release_global_domain_node(GlobalDomainReleaseCommand(imported.domain_id, imported.generation))
        assert worker._global_node_domains == {}
        assert borrowed.freed
        assert timeouts == [(0, 6.5), (1, 6.5)]
    finally:
        worker._global_node_domains.clear()
        worker._worker = None
        worker.close()


def mpi_domain_copy_controller(context):
    from simpler.task_interface import CommBufferSpec  # noqa: PLC0415

    worker = context.create_worker(num_sub_workers=0)
    captured = {}
    node_ids = tuple(spec.worker_id for spec in context.topology.children_of(0))
    try:
        worker.init()

        def parent_orch(orch, _args, _cfg):
            domain = orch.allocate_global_domain(
                name="mpi-global",
                members=((node_ids[0], 0), (node_ids[1], 0)),
                window_size=4096,
                buffers=(CommBufferSpec("payload", "uint8", 64, 64),),
                retain_after_run=True,
            )
            orch.copy_to_global_domain(domain, 0, b"node-zero", buffer="payload")
            orch.copy_to_global_domain(domain, 1, b"node-one", buffer="payload")
            captured["ranks"] = tuple(member.global_device_rank for member in domain.members)
            captured["handle"] = domain

        worker.run(parent_orch)
        assert not captured["handle"].freed

        def read_orch(orch, _args, _cfg):
            domain = orch.get_domain("mpi-global")
            try:
                captured["rank0"] = orch.copy_from_global_domain(domain, 0, len(b"node-zero"), buffer="payload")
                captured["rank1"] = orch.copy_from_global_domain(domain, 1, len(b"node-one"), buffer="payload")
            finally:
                domain.release()

        worker.run(read_orch)
        assert captured["rank0"] == b"node-zero"
        assert captured["rank1"] == b"node-one"
        assert captured["ranks"] == (0, 1)
        assert captured["handle"].freed
    finally:
        worker.close()


def test_mpi_chip_ranks_retain_copy_and_release_global_domain(tmp_path, monkeypatch):
    import json  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    from simpler.mpi_direct_supervisor import run_supervisor  # noqa: PLC0415

    if not (launcher := shutil.which("mpiexec") or shutil.which("mpirun")):
        return pytest.skip("MPI launcher unavailable")
    pytest.importorskip("mpi4py")
    repo = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(repo), os.environ.get("PYTHONPATH", ""))))
    ranks = []
    for worker_id in range(2):
        parent_rank = len(ranks) + 1
        ranks.append({"rank": parent_rank, "worker_id": worker_id, "host": "localhost", "platform": "a2a3sim"})
        ranks.append(
            {
                "rank": parent_rank + 1,
                "parent_rank": parent_rank,
                "level": 2,
                "worker_id": 0,
                "host": "localhost",
                "platform": "a2a3sim",
                "device_ids": [worker_id],
            }
        )
    topology = tmp_path / "topology.json"
    topology.write_text(json.dumps({"controller_host": "localhost", "executor_ranks": ranks}))
    reports = {}
    assert (
        run_supervisor(
            topology,
            "tests.ut.py.test_global_comm_domain:mpi_domain_copy_controller",
            mpirun_path=launcher,
            cleanup_reports=reports,
        )
        == 0
    )
    assert set(reports) == {0, 1, 2, 3, 4}
    assert all(report.cleanup == "succeeded" for report in reports.values())


def test_global_domain_control_ids_do_not_overlap_worker_controls():
    from simpler.remote_l3_protocol import ControlName  # noqa: PLC0415

    # Leaf C ABI operation codes and framed MPI controls are distinct namespaces.
    leaves = (
        CTRL_GLOBAL_DOMAIN_PREPARE,
        CTRL_GLOBAL_DOMAIN_IMPORT,
        CTRL_GLOBAL_DOMAIN_RELEASE,
        CTRL_GLOBAL_DOMAIN_COPY_TO,
        CTRL_GLOBAL_DOMAIN_COPY_FROM,
    )
    assert len(set(leaves)) == len(leaves)
    members = ControlName.__members__
    assert len(set(members.values())) == len(members)
    assert ControlName.ALLOC_DOMAIN != ControlName.COMMITTED_DEVICE_MEMORY
