from __future__ import annotations

import ctypes
import faulthandler
import gc
import importlib
import json
import os
import resource
import sys
from pathlib import Path

sys.dont_write_bytecode = True
from agent import create_backing, imported, native_read, native_write
from protocol import check_loaded, function, require, snapshot, stub_path
from rejection_copy import sentry_provenance


def run(arguments):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    faulthandler.disable()
    descriptors, size, trace_fd = json.loads(arguments)
    library = ctypes.CDLL(str(stub_path("normal")))
    loaded = check_loaded(library, "normal")
    interposers = ctypes.CDLL(None)
    provenance = sentry_provenance()
    native = importlib.import_module("_task_interface")
    require(Path(native.__file__).suffix == ".so", "rejection-compiled-extension")
    require(ctypes.sizeof(ctypes.c_size_t) == ctypes.sizeof(ctypes.c_uint64), "rejection-native-width")
    arm = function(interposers, "vmm_copy_sentry_arm", [ctypes.c_int], None)
    armed = function(interposers, "vmm_copy_sentry_armed", [], ctypes.c_int)
    entries = function(interposers, "vmm_copy_sentry_entries", [], ctypes.c_uint64)
    epoch = function(interposers, "vmm_tap_epoch", [ctypes.c_uint64], None)
    owners, identities = {}, {}
    warm = create_backing("rejection-warmup")
    try:
        os.ftruncate(warm, size)
        owner = imported(native, library, warm, size, "rejection-warmup")
        native_write(native, owner, bytes(size))
        require(native_read(native, owner, size) == bytes(size), "rejection-warmup")
        native._region_close(int(owner))
        del owner
        require(native._region_take_cleanup_error("rejection-warmup") == "", "rejection-warmup")
    finally:
        os.close(warm)
    function(interposers, "vmm_tap_init", [ctypes.c_int], None)(trace_fd)

    def reply(sequence, command, **extra):
        state = {slot: {"leases": native._region_active_leases(int(owner)),
                        "closing": native._region_closing_for_test(int(owner)),
                        "cleanup": native._region_peek_cleanup_error("rejection-" + slot)}
                 for slot, owner in owners.items()}
        print(json.dumps(dict(seq=sequence, cmd=command, pid=os.getpid(), snapshot=snapshot(library),
                              armed=armed(), entries=entries(), identities=identities, state=state,
                              **extra), sort_keys=True), flush=True)

    reply(0, "ready", provenance=provenance, stub=loaded, native=str(Path(native.__file__).resolve()))
    sequence = 0
    try:
        for line in sys.stdin:
            request = json.loads(line)
            sequence += 1
            require(request["seq"] == sequence, "rejection-request-order")
            epoch(sequence)
            command = request["cmd"]
            if command == "import":
                slot, token = request["slot"], request["token"]
                require(slot not in owners, "rejection-occupied-slot")
                owners[slot] = imported(native, library, descriptors[token], size, "rejection-" + slot)
                address = function(library, "vmm_stub_newest_mapping", [], ctypes.c_void_p)()
                physical = function(library, "vmm_stub_mapping_physical", [ctypes.c_void_p], ctypes.c_void_p)(address)
                identities[slot] = [int(owners[slot]), address, physical]
                reply(sequence, command)
            elif command == "arm":
                arm(request["value"])
                reply(sequence, command)
            elif command == "call":
                slot, direction = request["slot"], request["direction"]
                require(direction in ("to", "from"), "rejection-direction")
                host_bytes = bytes.fromhex(request["host"])
                require(len(host_bytes) == 128, "rejection-fixed-storage")
                host = ctypes.create_string_buffer(host_bytes, 128)
                pointer = ctypes.addressof(host) + 17
                name = "_host_vmm_copy_" + direction
                callback = getattr(native, name)
                invocation = dict(callable=name, native=str(Path(native.__file__).resolve()),
                                  handle=int(owners[slot]), generation=identities[slot],
                                  offset=request["offset"], count=request["count"], pointer=pointer,
                                  host_size=ctypes.sizeof(host), host_offset=17,
                                  host_before=host_bytes.hex(), completed=False, exception=None)
                try:
                    callback(int(owners[slot]), request["offset"], pointer, request["count"])
                except Exception as error:
                    invocation["exception"] = {"type": type(error).__name__, "message": str(error)}
                invocation["completed"] = True
                invocation["host_after"] = host.raw.hex()
                reply(sequence, command, invocation=invocation)
            elif command == "close":
                slot = request["slot"]
                owner = owners.pop(slot)
                native._region_close(int(owner))
                before_repeat = snapshot(library)
                native._region_close(int(owner))
                del owner
                gc.collect()
                require(snapshot(library) == before_repeat, "rejection-repeat-close")
                cleanup = native._region_take_cleanup_error("rejection-" + slot)
                reply(sequence, command, cleanup=cleanup)
            elif command == "exit":
                require(not owners, "rejection-live-exit")
                reply(sequence, command)
                return
            else:
                require(False, "rejection-command")
        require(False, "rejection-unacknowledged-eof")
    finally:
        arm(0)
        for owner in owners.values():
            native._region_close(int(owner))


if __name__ == "__main__":
    run(sys.argv[1])
