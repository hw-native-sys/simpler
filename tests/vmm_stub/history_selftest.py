from copy import deepcopy

from abi_selftest import fixture, lifecycle_frames
from abi_witness import AcquisitionModel
from protocol import reject, require
from resource_history import TemporalHistoryModel, replay


def failure_recovery_frames(backings, failure):
    failed = fixture(backings, failure)
    failed["request"].update(slot="failed", owner="owner-failed")
    expected = "aclrtUnmapMem failed with code 1" if failure == 3 else ""
    cleanup = {"epoch": 2, "command": "cleanup", "request": {"seq": 2, "cmd": "cleanup", "owner": "owner-failed"},
               "result": {"seq": 2, "cmd": "cleanup", "cleanup": {"peek": expected, "peek_again": expected,
                          "take": expected, "take_again": "", "unrelated": ""}},
               "events": [], "samples": [], "maps": failed["maps"]}
    frames = [failed, cleanup] + lifecycle_frames(backings)
    for epoch, frame in enumerate(frames[2:], 3):
        frame["epoch"] = frame["request"]["seq"] = frame["result"]["seq"] = epoch
        frame["request"].update(slot="recovery", owner="owner-recovery")
        for event in frame["events"]:
            event["epoch"] = epoch
    return frames


def self_tests(backings):
    for failure in (1, 2, 3):
        frames = failure_recovery_frames(backings, failure)
        native = replay(frames, AcquisitionModel(backings))
        temporal = replay(frames, TemporalHistoryModel())
        require(not native.slots and not native.physical and not native.reservations
                and not temporal.owners and not temporal.cleanup_errors
                and temporal.rolled_back[1]["failure"] == failure, "history-recovery-selftest")
        missed = deepcopy(frames)
        next(event for event in missed[0]["events"] if event["rc"] == 790001)["rc"] = 0
        reject(lambda: replay(missed, AcquisitionModel(backings)), "native-return-code")
        reject(lambda: replay(missed, TemporalHistoryModel()), "history-rollback-return")
        missing = deepcopy(frames)
        missing[0]["events"].pop()
        reject(lambda: replay(missing, AcquisitionModel(backings)), "native-return-completeness")
        reject(lambda: replay(missing, TemporalHistoryModel()), "history-rollback")
        if failure > 1:
            wrong_owner = deepcopy(frames)
            wrong_owner[0]["events"][-1]["physical"] += 4096
            reject(lambda: replay(wrong_owner, AcquisitionModel(backings)), "native-free-provenance")
            reject(lambda: replay(wrong_owner, TemporalHistoryModel()), "history-rollback-owner")
        if failure == 3:
            confused = deepcopy(frames)
            confused[1]["request"]["owner"] = "owner-recovery"
            reject(lambda: replay(confused, TemporalHistoryModel()), "history-owner-cleanup")
            missed = deepcopy(frames)
            missed[0]["result"]["exception"]["message"] = "unexpected"
            reject(lambda: replay(missed, AcquisitionModel(backings)), "native-acquisition-failure")
            reject(lambda: replay(missed, TemporalHistoryModel()), "history-reached-fault")
