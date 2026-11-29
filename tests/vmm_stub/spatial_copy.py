from __future__ import annotations

import os
from copy import deepcopy

from protocol import check_identity, require, reject


def updated(before, offset, payload):
    require(type(offset) is int and 0 <= offset < len(before)
            and 0 < len(payload) <= len(before) - offset, "spatial-request")
    result = bytearray(before)
    result[offset:offset + len(payload)] = payload
    return bytes(result)


def validate_write(before, after, offset, payload):
    expected = updated(before, offset, payload)
    require(len(after) == len(before), "spatial-length")
    require(after[offset:offset + len(payload)] == payload, "spatial-write-bytes")
    require(after[:offset] == before[:offset]
            and after[offset + len(payload):] == before[offset + len(payload):], "spatial-write-frame")
    require(after == expected, "spatial-reference")


def validate_host(result, expected, writing=False):
    before, after = bytes.fromhex(result["host_before"]), bytes.fromhex(result["host_after"])
    guard = bytes([0xB7]) * 23
    count = result["count"]
    require(len(before) == len(after) == len(guard) * 2 + count
            and before[:len(guard)] == before[-len(guard):] == guard, "spatial-host-shape")
    require(after[:len(guard)] == after[-len(guard):] == guard, "spatial-read-guards")
    require(after[len(guard):-len(guard)] == expected, "spatial-read-bytes")
    if writing:
        require(before == after, "spatial-source-frame")
    else:
        require(before[len(guard):-len(guard)] == bytes([0x6D]) * count, "spatial-host-shape")
    require(bytes.fromhex(result["data"]) == expected, "spatial-read-bytes")


def trial(variant="normal", construction="partition"):
    from driver import (Backings, Peer, close_region, import_region, ownership_closed,
                        ownership_import, pattern, read_region, record, write_region)

    observations = []
    with Backings() as backings, Peer(backings, variant) as peer:
        baseline = peer.latest
        first = import_region(peer)
        ownership_import(baseline, first, backings)
        alias_baseline = peer.latest
        alias = import_region(peer, "alias", "a")
        ownership_import(alias_baseline, alias, backings)
        require(all(left != right for left, right in zip(first["identity"], alias["identity"])),
                "spatial-alias-identity")
        isolated = import_region(peer, "isolated", "b")
        expected = backings.payloads["a"]
        size, page = backings.size, backings.size // 2
        target = pattern(size, 89)
        if construction == "partition":
            endpoints = (0, 17, page - 3, page + 8, size - 1, size)
            program = [(start, target[start:stop]) for start, stop in zip(endpoints, endpoints[1:])]
        elif construction in ("disjoint", "disjoint_reverse"):
            program = [(7, bytes([0x31]) * 13), (page - 3, bytes([0xC9]) * 11), (size - 1, b"\xE3")]
            if construction == "disjoint_reverse":
                program.reverse()
        elif construction == "overlap":
            program = [(page - 7, bytes([0x91]) * 19), (page - 3, bytes([0x42]) * 11),
                       (page + 2, bytes([0xE6]) * 3), (size - 1, b"\xF1")]
        elif construction == "control":
            offset = page - 3
            program = [(offset, bytes(value ^ 0x59 for value in expected[offset:offset + 11]))]
        else:
            raise ValueError(construction)
        for index, (offset, payload) in enumerate(program):
            before = os.pread(backings.descriptors["a"], size + 1, 0)
            result = peer.ask("write_slice", slot="alias" if index % 2 else "main",
                              offset=offset, count=len(payload), data=payload.hex())
            check_identity(result["identity"], alias["identity"] if index % 2 else first["identity"])
            after = os.pread(backings.descriptors["a"], size + 1, 0)
            expected = updated(expected, offset, payload)
            read = peer.ask("read_slice", slot="main" if index % 2 else "alias",
                            offset=offset, count=len(payload))
            check_identity(read["identity"], first["identity"] if index % 2 else alias["identity"])
            after_read = os.pread(backings.descriptors["a"], size + 1, 0)
            read_region(peer, after, "alias", alias["identity"])
            read_region(peer, backings.payloads["b"], "isolated", isolated["identity"])
            backings.external("b", backings.payloads["b"])
            backings.external("sentinel", backings.payloads["sentinel"])
            observation = dict(index=index, offset=offset, count=len(payload), payload=payload.hex(),
                               before=before.hex(), after=after.hex(), after_read=after_read.hex(),
                               expected=expected.hex(), write=result, read=read)
            observations.append(observation)
            record("spatial-operation", variant=variant, construction=construction, **observation)
        final = os.pread(backings.descriptors["a"], size + 1, 0)
        if construction == "partition":
            require(expected == target, "spatial-partition-reference")
            write_region(peer, target, "main")
            require(os.pread(backings.descriptors["a"], size + 1, 0) == final,
                    "spatial-partition-equivalence")
        for slot in ("isolated", "main", "alias"):
            close_region(peer, slot)
        ownership_closed(baseline, peer.latest, backings)
        require(peer.latest["snapshot"]["resources"] == [0, 0, 0]
                and peer.latest["snapshot"]["errors"] == baseline["snapshot"]["errors"], "spatial-cleanup")
        require(peer.native.validate_history(), "spatial-native-history")
        require(peer.mapping_checks and peer.attribution_checks, "spatial-observers-disabled")
        require(peer.process.poll() is None, "spatial-native-survival")
        record("spatial-native-complete", variant=variant, construction=construction,
               cleanup=True, native_history=True, fd_vma_observers=True,
               observations=len(observations), final=final.hex())
    for observation in observations:
        payload = bytes.fromhex(observation["payload"])
        before, after = bytes.fromhex(observation["before"]), bytes.fromhex(observation["after"])
        expected_hits = observation["index"] + 1 if variant != "normal" else 0
        require(observation["write"]["copy_fault_hits"] == observation["read"]["copy_fault_hits"]
                == expected_hits, "spatial-control-not-reached")
        validate_host(observation["write"], payload, writing=True)
        require(observation["after_read"] == observation["after"], "spatial-read-frame")
        validate_host(observation["read"], after[observation["offset"]:observation["offset"] + len(payload)])
        if variant == "short_partial":
            require(after[:observation["offset"]] == before[:observation["offset"]]
                    and after[observation["offset"] + len(payload):] == before[observation["offset"] + len(payload):],
                    "spatial-control-wrong-effect")
        elif variant == "overwide_partial":
            require(after[observation["offset"]:observation["offset"] + len(payload)] == payload,
                    "spatial-control-wrong-effect")
        validate_write(before, after, observation["offset"], payload)
        require(after == bytes.fromhex(observation["expected"]), "spatial-reference")
    return final


def clean_trials():
    trial()
    require(trial(construction="disjoint") == trial(construction="disjoint_reverse"),
            "spatial-disjoint-commutation")
    trial(construction="overlap")


def self_tests(backings):
    from abi_selftest import lifecycle_frames
    from abi_witness import AcquisitionModel

    seed = bytes(range(64))
    payload = b"frame"
    expected = updated(seed, 29, payload)
    validate_write(seed, expected, 29, payload)
    short = updated(seed, 29, payload[:-1])
    reject(lambda: validate_write(seed, short, 29, payload), "spatial-write-bytes")
    wide = bytearray(expected)
    wide[34] ^= 0xFF
    reject(lambda: validate_write(seed, bytes(wide), 29, payload), "spatial-write-frame")
    reject(lambda: updated(seed, 64, b"x"), "spatial-request")
    reject(lambda: updated(seed, 0, b""), "spatial-request")
    guard = bytes([0xB7]) * 23
    host = dict(count=5, data=payload.hex(), host_before=(guard + bytes([0x6D]) * 5 + guard).hex(),
                host_after=(guard + payload + guard).hex())
    validate_host(host, payload)
    wrong = deepcopy(host)
    wrong["host_after"] = (b"!" + bytes.fromhex(host["host_after"])[1:]).hex()
    reject(lambda: validate_host(wrong, payload), "spatial-read-guards")
    reject(lambda: validate_host(host, b"wrong"), "spatial-read-bytes")
    frames = lifecycle_frames(backings)
    for frame in frames[1:3]:
        command = "read_slice" if frame["command"] == "read" else "write_slice"
        frame["command"] = frame["request"]["cmd"] = frame["result"]["cmd"] = command
        frame["request"].update(offset=17, count=11)
        frame["events"] = frame["events"][:1]
        frame["events"][0].update(address=frames[0]["result"]["identity"][1] + 17, size=11,
                                    offset=11, flags=2 if command == "read_slice" else 1)
    model = AcquisitionModel(backings)
    for frame in frames:
        model.complete(frame)
    for field, value in (("address", frames[1]["events"][0]["address"] + 1), ("size", 10),
                         ("offset", 12), ("flags", 1)):
        bad = deepcopy(frames[1])
        bad["events"][0][field] = value
        model = AcquisitionModel(backings)
        model.complete(deepcopy(frames[0]))
        reject(lambda: model.complete(bad), "native-copy-provenance")
    for offset, count in ((True, 11), (17, False), (-1, 11), (backings.size, 1), (17, backings.size)):
        bad = deepcopy(frames[1])
        bad["request"].update(offset=offset, count=count)
        model = AcquisitionModel(backings)
        model.complete(deepcopy(frames[0]))
        reject(lambda: model.complete(bad), "native-copy-provenance")


def negative_trials():
    from driver import Backings

    with Backings() as backings:
        self_tests(backings)
    trial(construction="control")
    reject(lambda: trial("short_partial", "control"), "spatial-write-bytes")
    reject(lambda: trial("overwide_partial", "control"), "spatial-write-frame")
