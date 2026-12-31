from __future__ import annotations

from copy import deepcopy

from abi_witness import AcquisitionModel, FIELDS, PACKET, decode
from protocol import require, reject


def event(operation, epoch=1, rc=0, **values):
    result = dict.fromkeys(FIELDS, 0)
    result.update(magic=0x564D4D544150, version=1, pid=123, seq=operation, epoch=epoch, op=operation, rc=rc)
    result.update(values)
    return result


def fixture(backings, failure=None, epoch=1):
    token = backings.descriptors["a"]
    model = AcquisitionModel(backings)
    identity = model.identities[token]
    address, size, physical = 0x1000, backings.size, 0x700000
    neutral = "9000-a000 r--p 00000000 00:00 0\n"
    reserved = f"{address:x}-{address + size:x} ---p 00000000 00:00 0\n" + neutral
    mapped = f"{address:x}-{address + size:x} rw-s 00000000 {identity[0]:02x}:{identity[1]:02x} {identity[2]}\n" + neutral
    reserve = {"phase": 1, "address": address, "size": size, "token": token, "command": "import",
               "pid": 123, "maps": reserved, "expected": [(address, size, identity)], "released": []}
    release = {"phase": 2, "address": address, "size": size, "token": token, "command": "import",
               "pid": 123, "maps": neutral, "expected": [], "released": [(address, size)]}
    events = [event(1, epoch, physical=physical, token=token, flags=3),
              event(2, epoch, address=address, size=size),
              event(3, epoch, address=address, size=size, physical=physical)]
    samples = [reserve]
    result = {"seq": epoch, "cmd": "import", "handle": 99, "identity": [99, address, physical]}
    maps = mapped
    if failure:
        events = events[:failure]
        events[-1]["rc"] = 790001
        result = {"seq": epoch, "cmd": "import", "handle": None, "exception": {"type": "RuntimeError", "message":
                  ("aclrtMemImportFromShareableHandle", "aclrtReserveMemAddress", "aclrtMapMem")[failure - 1]
                  + " failed with code 790001"}}
        maps = neutral
        if failure == 1:
            events[0]["physical"] = 0
            samples = []
        elif failure == 2:
            events[-1]["address"] = 0
            events.append(event(6, epoch, physical=physical))
            samples = []
        else:
            events += [event(4, epoch, rc=1, address=address), event(5, epoch, address=address),
                       event(6, epoch, physical=physical)]
            samples.append(release)
    return {"epoch": epoch, "command": "import", "request": {"seq": epoch, "cmd": "import", "slot": "main"},
            "result": result, "events": events, "samples": samples, "maps": maps}


def lifecycle_frames(backings):
    imported = fixture(backings)
    identity = imported["result"]["identity"]
    address, size, physical = identity[1], backings.size, identity[2]
    frames = [imported]
    for epoch, command in ((2, "read"), (3, "write"), (4, "close"), (5, "close"), (6, "destroy")):
        events, samples = [], []
        maps = imported["maps"] if command in ("read", "write") else "9000-a000 r--p 00000000 00:00 0\n"
        if command in ("read", "write"):
            kinds = [2] if command == "read" else [1, 2]
            events = [event(7, epoch, address=address, size=size, offset=size, flags=kind) for kind in kinds]
        elif epoch == 4:
            events = [event(4, epoch, address=address), event(5, epoch, address=address),
                      event(6, epoch, physical=physical)]
            sample = deepcopy(fixture(backings, 3)["samples"][1])
            sample["command"] = command
            samples = [sample]
        frames.append({"epoch": epoch, "command": command, "request": {"seq": epoch, "cmd": command},
                       "result": {"seq": epoch, "cmd": command, "identity": identity},
                       "events": events, "samples": samples, "maps": maps})
    return frames


def positive_controls(backings):
    model = AcquisitionModel(backings)
    for frame in lifecycle_frames(backings):
        model.complete(frame)
    require(not model.slots and not model.physical and not model.reservations, "abi-selftest-final")
    for failure in (1, 2, 3):
        model = AcquisitionModel(backings)
        model.complete(fixture(backings, failure))
        require(not model.physical and not model.reservations, "abi-selftest-rollback")
        model.complete(fixture(backings, epoch=2))
    frame = fixture(backings, 3)
    frame["samples"][0]["maps"] = frame["samples"][0]["maps"].replace("1000-3000", "800-3800")
    AcquisitionModel(backings).complete(frame)
    frame = fixture(backings, 3)
    frame["samples"][0]["maps"] = frame["samples"][0]["maps"].replace("1000-3000 ---p 00000000 00:00 0",
        "1000-2000 ---p 00000000 00:00 0\n2000-3000 ---p 00000000 00:00 0")
    AcquisitionModel(backings).complete(frame)


def mutated_frame(backings, defect):
    frame = fixture(backings, 3)
    expected = "native-reservation-provenance"
    if defect == "address":
        frame["samples"][0]["address"] += 0x4000
    elif defect == "size":
        frame["samples"][0]["size"] //= 2
    elif defect == "token":
        frame["samples"][0]["token"] += 100
    elif defect == "command":
        frame["samples"][0]["command"] = "close"
        expected = "native-command-epoch"
    elif defect == "epoch":
        frame["events"][0]["epoch"] += 1
        expected = "native-command-epoch"
    elif defect == "missing":
        frame["events"].pop(1)
        expected = "native-return-completeness"
    elif defect == "duplicate":
        frame["events"].insert(1, deepcopy(frame["events"][1]))
        expected = "native-return-completeness"
    elif defect == "reordered":
        frame["events"][0], frame["events"][1] = frame["events"][1], frame["events"][0]
        expected = "native-return-completeness"
    elif defect == "checkpoint_missing":
        frame["samples"].clear()
        expected = "native-checkpoint-completeness"
    elif defect == "checkpoint_duplicate":
        frame["samples"].append(deepcopy(frame["samples"][-1]))
        expected = "native-checkpoint-completeness"
    elif defect == "map_address":
        frame["events"][2]["address"] += 0x4000
        expected = "native-map-provenance"
    elif defect == "wrong_failed_unmap":
        frame["events"][3]["rc"] = 0
        expected = "native-return-code"
    elif defect == "failed_output":
        frame = fixture(backings, 2)
        frame["events"][1]["address"] = 0x1000
        expected = "native-failed-output"
    else:
        raise ValueError(defect)
    return frame, expected


DEFECTS = ("address", "size", "token", "command", "epoch", "missing", "duplicate", "reordered",
           "checkpoint_missing", "checkpoint_duplicate", "map_address", "wrong_failed_unmap", "failed_output")


def self_tests(backings):
    positive_controls(backings)
    for defect in DEFECTS:
        frame, expected = mutated_frame(backings, defect)
        reject(lambda: AcquisitionModel(backings).complete(frame), expected)
    values = event(1, physical=123, token=7, flags=3)
    packet = PACKET.pack(*(values[field] for field in FIELDS))
    require(decode(packet, 123, 1, 1) == values, "abi-selftest-packet")
    for pid, sequence, epoch in ((124, 1, 1), (123, 2, 1), (123, 1, 2)):
        reject(lambda: decode(packet, pid, sequence, epoch), "native-packet-order")
    reject(lambda: decode(packet[:-1], 123, 1, 1), "native-packet-size")
