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
from protocol import HERE, check_loaded, function, require, snapshot, stub_path
from temporal_copy import gate_provenance


def emit(phase, **values):
    print(json.dumps(dict(phase=phase, pid=os.getpid(), **values), sort_keys=True), flush=True)


def acknowledge(expected):
    require(sys.stdin.readline().strip() == expected, "temporal-controller-ack", expected)


def reached(predicate, failure):
    deadline = time.monotonic() + 12
    polling = threading.Event()
    while not predicate():
        require(time.monotonic() < deadline, failure)
        polling.wait(0.001)


def run(arguments):
    descriptors, size, direction, phase, trace_fd, ack_fd, release_fd = json.loads(arguments)
    library = ctypes.CDLL(str(stub_path("normal")))
    loaded = check_loaded(library, "normal")
    gate = ctypes.CDLL(None)
    provenance = gate_provenance()
    native = importlib.import_module("_task_interface")
    require(Path(native.__file__).suffix == ".so", "temporal-compiled-extension")
    set_operation = function(gate, "vmm_temporal_operation", [ctypes.c_uint64], None)
    state = function(gate, "vmm_temporal_state", [], ctypes.c_int)
    owners = {}
    workers = []
    results = {}

    def worker(label, identity, callback):
        def invoke():
            set_operation(identity)
            result = {"done": False, "error": None}
            results[label] = result
            try:
                callback()
            except BaseException as error:
                result["error"] = {"type": type(error).__name__, "message": str(error)}
            finally:
                result["done"] = True
        thread = threading.Thread(target=invoke, name="temporal-" + label, daemon=True)
        workers.append(thread)
        thread.start()
        return thread

    def join(thread):
        thread.join(timeout=12)
        require(not thread.is_alive(), "temporal-worker-unjoined", thread.name)

    warm = create_backing("temporal-warmup")
    try:
        os.ftruncate(warm, size)
        owner = imported(native, library, warm, size, "temporal-warmup")
        native_write(native, owner, bytes(size))
        require(native_read(native, owner, size) == bytes(size), "temporal-warmup")
        native._region_close(int(owner))
        del owner
        require(native._region_take_cleanup_error("temporal-warmup") == "", "temporal-warmup")
    finally:
        os.close(warm)
    baseline = snapshot(library)
    emit("baseline", snapshot=baseline, provenance=provenance, stub=loaded,
         native=str(Path(native.__file__).resolve()))
    acknowledge("import")
    function(gate, "vmm_temporal_init", [ctypes.c_int] * 3, None)(trace_fd, ack_fd, release_fd)
    identities = {}
    try:
        for slot, token, operation in (("target", "a", 10), ("sibling", "b", 20)):
            set_operation(operation)
            owners[slot] = imported(native, library, descriptors[token], size, "temporal-" + slot)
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
        kind = 1 if direction == "to" else 2
        phase_number = {"disabled": 0, "pre": 1, "post": 2, "bypass": 3}[phase]
        function(gate, "vmm_temporal_arm", [ctypes.c_size_t] * 3 + [ctypes.c_int] * 2, None)(
            identities["target"][1] + offset, pointer, count, kind, phase_number)
        emit("ready", identities=identities, snapshot=snapshot(library), offset=offset, count=count,
             host_before=host_before.hex(), host_pointer=pointer, payload=payload.hex())
        acknowledge("start")
        copy_call = native._host_vmm_copy_to if direction == "to" else native._host_vmm_copy_from
        copy_thread = worker("copy", 100, lambda: copy_call(handle, offset, pointer, count))
        if phase in ("pre", "post"):
            reached(lambda: state() == 1 or results.get("copy", {}).get("done"), "temporal-entry-missing")
            require(state() == 1 and not results["copy"]["done"], "temporal-entry-missing", results)
            close_thread = worker("close", 200, lambda: native._region_close(handle))
            reached(lambda: native._region_closing_for_test(handle), "temporal-closing-missing")
            leases = native._region_active_leases(handle)
            require(leases == 1 and not results["copy"]["done"] and not results["close"]["done"],
                    "temporal-premature-completion", results)
            admission = None
            try:
                copy_call(handle, offset, pointer, count)
            except RuntimeError as error:
                admission = {"type": type(error).__name__, "message": str(error)}
            require(admission == {"type": "RuntimeError", "message": "mapped-region handle is closed or unknown"},
                    "temporal-admission", admission)
            set_operation(300)
            sibling_payload = bytes(value ^ 0xA3 for value in os.pread(descriptors["b"], size, 0))
            native_write(native, owners["sibling"], sibling_payload)
            sibling_observed = native_read(native, owners["sibling"], size)
            require(sibling_observed == sibling_payload, "temporal-sibling-progress")
            emit("parked", state=state(), closing=native._region_closing_for_test(handle), leases=leases,
                 results=results, snapshot=snapshot(library), admission=admission, identities=identities,
                 host_parked=host.raw.hex(), sibling=sibling_observed.hex())
            acknowledge("released")
        else:
            join(copy_thread)
            close_thread = worker("close", 200, lambda: native._region_close(handle))
        join(copy_thread)
        join(close_thread)
        require(all(result["done"] and result["error"] is None for result in results.values()),
                "temporal-thread-error", results)
        set_operation(201)
        native._region_close(handle)
        before_repeat = snapshot(library)
        set_operation(202)
        del owners["target"]
        gc.collect()
        require(snapshot(library) == before_repeat, "temporal-repeat-cleanup")
        set_operation(400)
        native._region_close(identities["sibling"][0])
        del owners["sibling"]
        gc.collect()
        cleanup = {slot: native._region_take_cleanup_error("temporal-" + slot) for slot in identities}
        emit("complete", state=state(), results=results, snapshot=snapshot(library), cleanup=cleanup,
             host_after=host.raw.hex(), identities=identities, joined=all(not thread.is_alive() for thread in workers))
        acknowledge("exit")
    finally:
        if all(not thread.is_alive() for thread in workers):
            for owner in owners.values():
                native._region_close(int(owner))


if __name__ == "__main__":
    try:
        run(sys.argv[1])
    except BaseException as error:
        emit("error", error={"type": type(error).__name__, "message": str(error)})
        raise
