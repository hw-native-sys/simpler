from __future__ import annotations

import ctypes
import gc
import importlib
import json
import os
import sys
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True
from agent import create_backing, imported, native_read, native_write
from error_copy import gate_provenance
from protocol import check_loaded, function, require, snapshot, stub_path


def emit(phase, **values):
    print(json.dumps(dict(phase=phase, pid=os.getpid(), **values), sort_keys=True), flush=True)


def acknowledge(expected):
    require(sys.stdin.readline().strip() == expected, "copy-error-controller-ack", expected)


def reached(predicate, failure):
    deadline = time.monotonic() + 12
    polling = threading.Event()
    while not predicate():
        require(time.monotonic() < deadline, failure)
        polling.wait(0.001)


def run(arguments):
    descriptors, size, direction, effect, schedule, control, omit_read, trace_fd, ack_fd, release_fd = json.loads(arguments)
    library = ctypes.CDLL(str(stub_path("normal")))
    loaded = check_loaded(library, "normal")
    gate = ctypes.CDLL(None)
    provenance = gate_provenance()
    native = importlib.import_module("_task_interface")
    require(Path(native.__file__).suffix == ".so", "copy-error-compiled-extension")
    operation = function(gate, "vmm_error_operation", [ctypes.c_uint64] * 2, None)
    state = function(gate, "vmm_error_state", [], ctypes.c_int)
    hits = function(gate, "vmm_error_hits", [], ctypes.c_int)
    disable = function(gate, "vmm_error_disable", [], None)
    owners, identities, results = {}, {}, {}
    workers = []
    gated = schedule == "closing"

    def worker(label, identity, owner, callback):
        result = {"done": False, "error": None}
        results[label] = result

        def invoke():
            operation(identity, owner)
            try:
                callback()
            except BaseException as error:
                result["error"] = {"type": type(error).__name__, "message": str(error)}
            finally:
                result["done"] = True
        thread = threading.Thread(target=invoke, name="copy-error-" + label, daemon=True)
        workers.append(thread)
        thread.start()
        return thread

    def join(thread):
        thread.join(timeout=12)
        require(not thread.is_alive(), "copy-error-worker-unjoined", thread.name)

    def owner_state():
        return {slot: {"leases": native._region_active_leases(int(owner)),
                       "closing": native._region_closing_for_test(int(owner)),
                       "cleanup": native._region_peek_cleanup_error("copy-error-" + slot)}
                for slot, owner in owners.items()}

    warm = create_backing("copy-error-warmup")
    try:
        os.ftruncate(warm, size)
        owner = imported(native, library, warm, size, "copy-error-warmup")
        native_write(native, owner, bytes(size))
        require(native_read(native, owner, size) == bytes(size), "copy-error-warmup")
        native._region_close(int(owner))
        del owner
        require(native._region_take_cleanup_error("copy-error-warmup") == "", "copy-error-warmup")
    finally:
        os.close(warm)
    baseline = snapshot(library)
    emit("baseline", snapshot=baseline, provenance=provenance, stub=loaded,
         native=str(Path(native.__file__).resolve()), hits=hits())
    acknowledge("import")
    function(gate, "vmm_error_init", [ctypes.c_int] * 3, None)(trace_fd, ack_fd, release_fd)
    try:
        for slot, token, identity in (("target", "a", 10), ("sibling", "b", 20)):
            operation(identity, 0)
            owners[slot] = imported(native, library, descriptors[token], size, "copy-error-" + slot)
            address = function(library, "vmm_stub_newest_mapping", [], ctypes.c_void_p)()
            physical = function(library, "vmm_stub_mapping_physical", [ctypes.c_void_p], ctypes.c_void_p)(address)
            identities[slot] = [int(owners[slot]), address, physical]
        handle = identities["target"][0]
        offset, count, guard_size = size // 2 - 7, 31, 23
        seeded = os.pread(descriptors["a"], size, 0)
        payload = bytes(value ^ 0x59 for value in seeded[offset:offset + count])
        guard = bytes([0xB7]) * guard_size
        host_before = guard + (payload if direction == "to" else bytes([0x6D]) * count) + guard
        host = ctypes.create_string_buffer(host_before, len(host_before))
        pointer = ctypes.addressof(host) + guard_size
        function(gate, "vmm_error_arm", [ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
                 + [ctypes.c_int] * 6, None)(
            handle + (1 if control == "miss" else 0), identities["target"][1] + offset, pointer, count,
            1 if direction == "to" else 2, int(effect == "after"), int(control == "mask"),
            int(gated), 1, 0 if control == "clean" else 731)
        emit("ready", identities=identities, snapshot=snapshot(library), offset=offset, count=count,
             host_before=host_before.hex(), host_pointer=pointer, payload=payload.hex(), state=owner_state())
        acknowledge("start")
        copy_call = native._host_vmm_copy_to if direction == "to" else native._host_vmm_copy_from
        copy_thread = worker("copy", 100, handle, lambda: copy_call(handle, offset, pointer, count))
        if gated:
            reached(lambda: state() == 1 or results["copy"]["done"], "copy-error-entry-missing")
            require(state() == 1 and not results["copy"]["done"], "copy-error-entry-missing")
            close_thread = worker("close", 200, handle, lambda: native._region_close(handle))
            reached(lambda: native._region_closing_for_test(handle), "copy-error-closing-missing")
            admission = None
            try:
                copy_call(handle, offset, pointer, count)
            except RuntimeError as error:
                admission = {"type": type(error).__name__, "message": str(error)}
            operation(300, identities["sibling"][0])
            sibling_payload = bytes(value ^ 0xA3 for value in os.pread(descriptors["b"], size, 0))
            native_write(native, owners["sibling"], sibling_payload)
            require(native_read(native, owners["sibling"], size) == sibling_payload, "copy-error-sibling-progress")
            emit("parked", gate_state=state(), hits=hits(), state=owner_state(), results=results,
                 snapshot=snapshot(library), admission=admission, identities=identities,
                 host_parked=host.raw.hex(), sibling=sibling_payload.hex())
            acknowledge("released")
        else:
            join(copy_thread)
            emit("error_complete", results=results, snapshot=snapshot(library), state=owner_state(),
                 hits=hits(), host_after=host.raw.hex(), identities=identities)
            acknowledge("recover")
            disable()
            function(gate, "vmm_error_omit_recovery_read", [ctypes.c_int], None)(int(omit_read))
            recovery = []
            recovery_storage = []
            for slot, token in (("target", "a"), ("sibling", "b")):
                recovery_offset, recovery_count = size - 47, 29
                payload_recovery = bytes((index * 19 + (41 if slot == "target" else 83)) % 256
                                         for index in range(recovery_count))
                storage_before = guard + payload_recovery + guard
                destination_before = guard + bytes(value ^ 0xFF for value in payload_recovery) + guard
                source_storage = ctypes.create_string_buffer(storage_before, len(storage_before))
                destination_storage = ctypes.create_string_buffer(destination_before, len(destination_before))
                recovery_storage.extend((source_storage, destination_storage))
                source_pointer = ctypes.addressof(source_storage) + guard_size
                destination_pointer = ctypes.addressof(destination_storage) + guard_size
                operation(300, identities[slot][0])
                native._host_vmm_copy_to(int(owners[slot]), recovery_offset, source_pointer, recovery_count)
                native._host_vmm_copy_from(int(owners[slot]), recovery_offset, destination_pointer, recovery_count)
                recovery.append(dict(slot=slot, offset=recovery_offset, count=recovery_count,
                                     source_pointer=source_pointer, destination_pointer=destination_pointer,
                                     source_before=storage_before.hex(), source_after=source_storage.raw.hex(),
                                     destination_before=destination_before.hex(),
                                     destination_after=destination_storage.raw.hex()))
            emit("recovered", results=results, snapshot=snapshot(library), state=owner_state(), hits=hits(),
                 identities=identities, recovery=recovery)
            acknowledge("close")
            close_thread = worker("close", 200, handle, lambda: native._region_close(handle))
        join(copy_thread)
        join(close_thread)
        operation(201, handle)
        native._region_close(handle)
        before_repeat = snapshot(library)
        operation(202, handle)
        del owners["target"]
        gc.collect()
        require(snapshot(library) == before_repeat, "copy-error-repeat-cleanup")
        operation(400, identities["sibling"][0])
        native._region_close(identities["sibling"][0])
        del owners["sibling"]
        gc.collect()
        cleanup = {slot: native._region_take_cleanup_error("copy-error-" + slot) for slot in identities}
        emit("complete", gate_state=state(), hits=hits(), results=results, snapshot=snapshot(library), cleanup=cleanup,
             host_after=host.raw.hex(), identities=identities, joined=all(not thread.is_alive() for thread in workers))
        acknowledge("exit")
    finally:
        disable()
        if all(not thread.is_alive() for thread in workers):
            for owner in owners.values():
                native._region_close(int(owner))


if __name__ == "__main__":
    try:
        run(sys.argv[1])
    except BaseException as error:
        emit("error", error={"type": type(error).__name__, "message": str(error)})
        raise
