from __future__ import annotations

from copy import deepcopy

from abi_witness import AcquisitionModel
from legacy_abi_witness import AcquisitionModel as LegacyAcquisitionModel
from protocol import require, reject


class TemporalHistoryModel:
    def __init__(self):
        self.owners = {}
        self.handles = set()
        self.epoch = 0
        self.rolled_back = {}
        self.cleanup_errors = {}

    def complete(self, frame):
        require(frame["epoch"] == self.epoch + 1, "history-epoch")
        self.epoch = frame["epoch"]
        command = frame["command"]
        slot = frame["request"].get("slot", "main")
        events = frame["events"]
        if command == "import":
            require(slot not in self.owners, "history-import")
            exception = frame["result"].get("exception")
            if exception is not None:
                symbols = ("aclrtMemImportFromShareableHandle", "aclrtReserveMemAddress", "aclrtMapMem")
                failures = [operation for operation, symbol in enumerate(symbols, 1)
                            if exception == {"type": "RuntimeError", "message": symbol + " failed with code 790001"}]
                require(len(failures) == 1 and frame["result"].get("handle") is None,
                        "history-reached-fault")
                failure = failures[0]
                require([event["op"] for event in events] == {1: [1], 2: [1, 2, 6],
                        3: [1, 2, 3, 4, 5, 6]}[failure], "history-rollback")
                require(all(event["rc"] == (790001 if event["op"] == failure else
                        1 if failure == 3 and event["op"] == 4 else 0) for event in events),
                        "history-rollback-return")
                if failure > 1:
                    require(events[0]["physical"] > 0 and events[-1]["physical"] == events[0]["physical"],
                            "history-rollback-owner")
                else:
                    require(events[0]["physical"] == 0, "history-rollback-owner")
                if failure == 2:
                    require(events[1]["address"] == 0, "history-rollback-owner")
                if failure == 3:
                    require(events[1]["address"] > 0 and all(event["address"] == events[1]["address"]
                            for event in events[2:5]) and events[2]["physical"] == events[0]["physical"],
                            "history-rollback-owner")
                owner = frame["request"]["owner"]
                require(owner not in self.cleanup_errors, "history-owner-cleanup")
                self.cleanup_errors[owner] = "aclrtUnmapMem failed with code 1" if failure == 3 else ""
                self.rolled_back[self.epoch] = {"slot": slot, "owner": owner, "failure": failure,
                                                "state": "rolled_back"}
                return True
            require([event["op"] for event in events] == [1, 2, 3]
                    and all(event["rc"] == 0 for event in events), "history-acquisition")
            identity = frame["result"]["identity"]
            require(identity[0] not in self.handles, "history-handle-reuse")
            require(identity[1] == events[1]["address"] and identity[2] == events[0]["physical"],
                    "history-acquisition")
            require(all(value["state"] != "live" or value["identity"][1] != identity[1]
                        for value in self.owners.values()), "history-live-alias")
            self.handles.add(identity[0])
            self.owners[slot] = {"generation": self.epoch, "identity": list(identity), "state": "live",
                                 "owner": frame["request"].get("owner"), "token": events[0]["token"]}
        elif command in ("close", "destroy", "read", "write"):
            require(slot in self.owners, "history-owner")
            owner = self.owners[slot]
            require(frame["result"]["identity"] == owner["identity"], "history-owner-identity")
            if command in ("close", "destroy"):
                expected = [4, 5, 6] if owner["state"] == "live" else []
                require([event["op"] for event in events] == expected,
                        "history-stale-effects" if not expected else "history-cleanup")
                if expected:
                    require(events[0]["address"] == events[1]["address"] == owner["identity"][1]
                            and events[2]["physical"] == owner["identity"][2], "history-cleanup-owner")
                owner["state"] = "closed" if command == "close" else "destroyed"
                if command == "destroy":
                    del self.owners[slot]
            else:
                require(owner["state"] == "live", "history-copy-closed")
                require([event["op"] for event in events] == ([7] if command == "read" else [7, 7])
                        and all(event["address"] == owner["identity"][1] for event in events), "history-copy-owner")
        else:
            require(not events, "history-unexpected-effects")
            if command == "cleanup":
                expected = self.cleanup_errors.pop(frame["request"]["owner"], "")
                require(frame["result"].get("cleanup") == {"peek": expected, "peek_again": expected,
                        "take": expected, "take_again": "", "unrelated": ""}, "history-owner-cleanup")
        return True


def replay(frames, model):
    for frame in frames:
        model.complete(frame)
    return model


def reuse_prerequisite(frames):
    imports = [frame for frame in frames if frame["command"] == "import"
               and frame["request"].get("slot") in ("retained", "survivor")
               and frame["result"].get("exception") is None]
    require(len(imports) == 2, "history-reuse-prerequisite")
    first, second = imports
    require(first["request"]["slot"] == "retained" and second["request"]["slot"] == "survivor"
            and first["result"]["identity"][1] == second["result"]["identity"][1]
            and first["result"]["identity"][0] != second["result"]["identity"][0]
            and first["events"][0]["token"] != second["events"][0]["token"], "history-reuse-unreached")
    closed = [frame for frame in frames if frame["command"] == "close"
              and frame["request"].get("slot") == "retained" and first["epoch"] < frame["epoch"] < second["epoch"]]
    require(len(closed) == 1 and [event["op"] for event in closed[0]["events"]] == [4, 5, 6],
            "history-reuse-prerequisite")
    return first, second


def canonical(frame):
    request = frame["request"]
    events = []
    for event in frame["events"]:
        events.append((event["op"], event["rc"], event["size"], event["offset"], event["flags"]))
    result = frame["result"]
    return {"command": frame["command"], "slot": request.get("slot", "main"),
            "events": events, "resources": result["snapshot"]["resources"],
            "errors": result["snapshot"]["errors"], "hits": result["snapshot"]["hits"],
            "data": result.get("data"), "exception": result.get("exception")}


def equivalent(reference, challenged):
    require(reference == challenged, "history-equivalence", {"reference": reference, "challenged": challenged})


def stale_noop(before, frame):
    require(not frame["events"] and frame["result"]["snapshot"] == before["snapshot"]
            and frame["result"]["inventory"] == before["inventory"], "history-stale-effects")


def reduced_seed(frames):
    first, second = reuse_prerequisite(frames)
    stale = next(frame for frame in frames if frame["epoch"] > second["epoch"]
                 and frame["command"] in ("close", "destroy")
                 and frame["request"].get("slot") == "retained")
    prefix = [frame for frame in frames if frame["epoch"] <= stale["epoch"]]
    dependencies = [frame for frame in prefix if frame["command"] == "import"
                    or frame["command"] == "close" and frame["request"].get("slot") == "retained"
                    or frame is stale]
    for epoch, frame in enumerate(dependencies, 1):
        frame = deepcopy(frame)
        frame["epoch"] = frame["request"]["seq"] = frame["result"]["seq"] = epoch
        for event in frame["events"]:
            event["epoch"] = epoch
        yield frame


def negative_replays(backings, frames, recorder):
    first, second = reuse_prerequisite(frames)
    stale_index = next(index for index, frame in enumerate(frames) if frame["epoch"] > second["epoch"]
                       and frame["command"] == "close" and frame["request"].get("slot") == "retained")
    survivor_close = next(frame for frame in frames if frame["command"] == "close"
                          and frame["request"].get("slot") == "survivor" and frame["events"])
    confused = deepcopy(frames)
    confused[stale_index]["events"] = deepcopy(survivor_close["events"])
    for event in confused[stale_index]["events"]:
        event["epoch"] = confused[stale_index]["epoch"]
    reject(lambda: replay(confused, AcquisitionModel(backings)), "native-return-completeness")
    reject(lambda: replay(confused, TemporalHistoryModel()), "history-stale-effects")
    reject(lambda: stale_noop(frames[stale_index - 1]["result"], confused[stale_index]), "history-stale-effects")
    missing = deepcopy(frames)
    missing[0]["events"].pop()
    reject(lambda: replay(missing, AcquisitionModel(backings)), "native-return-completeness")
    reject(lambda: replay(missing, TemporalHistoryModel()), "history-acquisition")
    swapped = deepcopy(frames)
    swapped[stale_index]["request"]["slot"] = "survivor"
    swapped[stale_index]["result"]["identity"] = second["result"]["identity"]
    reject(lambda: replay(swapped, AcquisitionModel(backings)), "native-return-completeness")
    reject(lambda: replay(swapped, TemporalHistoryModel()), "history-cleanup")
    reused_handle = deepcopy(frames)
    imported = reused_handle[second["epoch"] - 1]
    imported["result"]["handle"] = imported["result"]["identity"][0] = first["result"]["identity"][0]
    reject(lambda: replay(reused_handle, AcquisitionModel(backings)), "native-generation-handle")
    reject(lambda: replay(reused_handle, TemporalHistoryModel()), "history-handle-reuse")
    reduced = list(reduced_seed(frames))
    replay(reduced, AcquisitionModel(backings))
    replay(reduced, TemporalHistoryModel())
    reject(lambda: replay(reduced, LegacyAcquisitionModel(backings)), "native-return-completeness")
    recorder("history-synthetic-rejections", defects=["live-cleanup-as-stale", "missing-map", "slot-swap", "handle-reuse"],
             evidence_class="observation-mutations-not-native-mutants", reduced_seed=reduced)


def recovery_interleave(peer, backings, operation, survivor, selected, stale_intervention):
    from driver import (ACQUISITIONS, FRONTIERS, cleanup_owner, import_region, ownership_import,
                        read_region, transition)
    from protocol import OPERATIONS
    baseline = peer.latest
    peer.ask("fault", operation=operation)
    selected.append(canonical(peer.native.frames[-1]))
    failed = peer.ask("import", slot="failed", token="a", owner="owner-failed")
    require(failed.get("exception") == {"type": "RuntimeError", "message":
            ACQUISITIONS[operation] + " failed with code 790001"} and failed.get("handle") is None,
            "history-reached-fault")
    attempts, successes, errors, cleanup = FRONTIERS[operation]
    transition(baseline["snapshot"], failed["snapshot"], attempts, successes, errors, 1, (1, 1, 1))
    require(failed["inventory"] == baseline["inventory"], "history-rollback-descriptors")
    selected.append(canonical(peer.native.frames[-1]))
    stale_intervention()
    cleanup_owner(peer, "owner-failed", cleanup)
    selected.append(canonical(peer.native.frames[-1]))
    cleanup_owner(peer, "owner-retained")
    cleanup_owner(peer, "owner-survivor")
    read_region(peer, backings.payloads["b"], "survivor", survivor)
    peer.ask("disable")
    selected.append(canonical(peer.native.frames[-1]))
    recovery_baseline = peer.latest
    recovered = import_region(peer, "recovery", "a")
    transition(failed["snapshot"], recovered["snapshot"], OPERATIONS[:3], resources=(2, 2, 2))
    require(all(left != right for left, right in zip(recovered["identity"], survivor)), "history-live-alias")
    ownership_import(recovery_baseline, recovered, backings)
    selected.append(canonical(peer.native.frames[-1]))
    read_region(peer, backings.payloads["a"], "recovery", recovered["identity"])
    selected.append(canonical(peer.native.frames[-1]))
    read_region(peer, backings.payloads["b"], "survivor", survivor)
    return recovered["identity"]


def recovery_negative_replays(backings, frames, recorder):
    failed_index = next(index for index, frame in enumerate(frames)
                        if frame["command"] == "import" and frame["result"].get("exception"))
    failure = frames[failed_index]
    missed = deepcopy(frames)
    reached_event = next(event for event in missed[failed_index]["events"] if event["rc"] == 790001)
    reached_event["rc"] = 0
    reject(lambda: replay(missed, AcquisitionModel(backings)), "native-return-code")
    reject(lambda: replay(missed, TemporalHistoryModel()), "history-rollback-return")
    missing = deepcopy(frames)
    missing[failed_index]["events"].pop()
    reject(lambda: replay(missing, AcquisitionModel(backings)), "native-return-completeness")
    reject(lambda: replay(missing, TemporalHistoryModel()), "history-rollback")
    defects = ["missed-fault-return", "missing-rollback-return"]
    if len(failure["events"]) > 1:
        swapped = deepcopy(frames)
        survivor = next(frame for frame in frames if frame["command"] == "import"
                        and frame["request"].get("slot") == "survivor")
        swapped[failed_index]["events"][-1]["physical"] = survivor["result"]["identity"][2]
        reject(lambda: replay(swapped, AcquisitionModel(backings)), "native-free-provenance")
        reject(lambda: replay(swapped, TemporalHistoryModel()), "history-rollback-owner")
        defects.append("rollback-frees-survivor")
    if len(failure["events"]) == 6:
        confused = deepcopy(frames)
        cleanup = next(frame for frame in confused if frame["command"] == "cleanup"
                       and frame["request"]["owner"] == "owner-failed")
        cleanup["request"]["owner"] = "owner-survivor"
        reject(lambda: replay(confused, TemporalHistoryModel()), "history-owner-cleanup")
        defects.append("rollback-report-as-survivor")
    recorder("history-recovery-synthetic-rejections", defects=defects,
             evidence_class="observation-mutations-not-native-mutants")


def native_trial(interventions, operation=None, recovery_first=True):
    from driver import (Backings, Peer, cleanup_owner, close_region, import_region, ownership_closed,
                        ownership_import, pattern, read_region, record, transition, write_region)
    from protocol import OPERATIONS
    with Backings() as backings, Peer(backings, attribution_checks=False) as peer:
        baseline = peer.latest
        selected = []
        first = import_region(peer, "retained", "a")
        ownership_import(baseline, first, backings)
        selected.append(canonical(peer.native.frames[-1]))
        closed = peer.ask("close", slot="retained")
        transition(first["snapshot"], closed["snapshot"], OPERATIONS[3:])
        ownership_closed(baseline, closed, backings)
        cleanup_owner(peer, "owner-retained")
        selected.append(canonical(peer.native.frames[-2]))
        second = import_region(peer, "survivor", "b")
        require(second["identity"][1] == first["identity"][1], "history-reuse-unreached",
                {"old": first["identity"], "new": second["identity"]})
        require(second["identity"][0] != first["identity"][0], "history-handle-reuse")
        ownership_import(baseline, second, backings, "b")
        selected.append(canonical(peer.native.frames[-1]))
        read_region(peer, backings.payloads["b"], "survivor", second["identity"])
        selected.append(canonical(peer.native.frames[-1]))
        def stale_operations(commands):
            for command in commands:
                before = peer.latest
                peer.ask(command, slot="retained")
                stale_noop(before, peer.native.frames[-1])
                require(peer.process.poll() is None, "history-child-exited")
                read_region(peer, backings.payloads["b"], "survivor", second["identity"])
                backings.external("a", backings.payloads["a"])
                backings.external("b", backings.payloads["b"])
                cleanup_owner(peer, "owner-retained")

        recovery = None
        if operation:
            stale_operations(interventions[:1])
            recovery = recovery_interleave(peer, backings, operation, second["identity"], selected,
                                           lambda: stale_operations(("close",) if interventions else ()))
            stale_operations(interventions[1:])
            recovery_payload = pattern(backings.size, 197)
            write_region(peer, recovery_payload, "recovery")
            selected.append(canonical(peer.native.frames[-1]))
            backings.external("a", recovery_payload)
            read_region(peer, backings.payloads["b"], "survivor", second["identity"])
            if recovery_first:
                recovery_close_index = len(peer.native.frames)
                close_region(peer, "recovery")
                selected.append(canonical(peer.native.frames[recovery_close_index]))
                read_region(peer, backings.payloads["b"], "survivor", second["identity"])
        else:
            stale_operations(interventions)
        payload = pattern(backings.size, 211)
        write_region(peer, payload, "survivor")
        selected.append(canonical(peer.native.frames[-1]))
        backings.external("b", payload)
        backings.external("a", recovery_payload if operation else backings.payloads["a"])
        close_index = len(peer.native.frames)
        close_region(peer, "survivor")
        selected.append(canonical(peer.native.frames[close_index]))
        if recovery is not None and not recovery_first:
            read_region(peer, recovery_payload, "recovery", recovery)
            backings.external("a", recovery_payload)
            recovery_close_index = len(peer.native.frames)
            close_region(peer, "recovery")
            selected.append(canonical(peer.native.frames[recovery_close_index]))
        if "destroy" not in interventions:
            peer.ask("destroy", slot="retained")
            cleanup_owner(peer, "owner-retained")
        ownership_closed(baseline, peer.latest, backings)
        require(peer.process.poll() is None, "history-child-exited")
        frames = peer.native.frames
        reuse_prerequisite(frames)
        temporal = replay(frames, TemporalHistoryModel())
        repaired = replay(frames, AcquisitionModel(backings))
        require(not temporal.owners and not temporal.cleanup_errors and not repaired.slots and not repaired.physical
                and not repaired.reservations, "history-final-resources")
        require(len(temporal.rolled_back) == int(operation is not None), "history-reached-fault")
        if interventions:
            reject(lambda: replay(frames, LegacyAcquisitionModel(backings)), "native-return-completeness")
            negative_replays(backings, frames, record)
            if operation:
                recovery_negative_replays(backings, frames, record)
        record("history-native-complete", interventions=interventions, operation=operation,
               recovery_first=recovery_first, rolled_back=temporal.rolled_back, selected=selected, frames=frames,
               reused_address=first["identity"][1], first_identity=first["identity"], second_identity=second["identity"],
               child_alive=peer.process.poll() is None, evidence_class="compiled-binding-history")
        return selected


def programs():
    for repetitions in (1, 2):
        for destroy_before_survivor_close in (False, True):
            yield ("close",) * repetitions + (("destroy",) if destroy_before_survivor_close else ())


def run():
    from driver import Backings, record
    from history_selftest import self_tests
    with Backings() as backings:
        self_tests(backings)
    reference = native_trial(())
    for program in programs():
        challenged = native_trial(program)
        equivalent(reference, challenged)
        altered = deepcopy(challenged)
        altered[-1]["events"] = []
        reject(lambda: equivalent(reference, altered), "history-equivalence")
        record("history-relation-complete", program=program, temporal_and_metamorphic_accept=True,
               synthetic_equivalence_rejection=True, review_status="unreviewed")
    for operation in ("import", "reserve", "map"):
        for recovery_first in (False, True):
            reference = native_trial((), operation, recovery_first)
            for program in (("close", "close"), ("close", "close", "destroy")):
                challenged = native_trial(program, operation, recovery_first)
                equivalent(reference, challenged)
                record("history-recovery-relation-complete", operation=operation, program=program,
                       recovery_first=recovery_first, temporal_and_metamorphic_accept=True,
                       review_status="unreviewed")
