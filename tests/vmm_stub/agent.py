from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import os
import resource
import sys
from pathlib import Path

sys.dont_write_bytecode = True
from protocol import DEVICE, HERE, check_loaded, digest, function, require, snapshot, stub_path
from abi_witness import check_tap


def create_backing(name):
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, 1)
    libc = ctypes.CDLL(None, use_errno=True)
    descriptor = function(libc, "memfd_create", [ctypes.c_char_p, ctypes.c_uint], ctypes.c_int)(name.encode(), 1)
    if descriptor < 0:
        raise OSError(ctypes.get_errno(), "memfd_create")
    return descriptor


def native_read(native, handle, size):
    destination = ctypes.create_string_buffer(size)
    native._host_vmm_copy_from(int(handle), 0, ctypes.addressof(destination), size)
    require(native._region_active_leases(int(handle)) == 0, "read-lease")
    return destination.raw


def native_write(native, handle, payload):
    source = ctypes.create_string_buffer(payload, len(payload))
    native._host_vmm_copy_to(int(handle), 0, ctypes.addressof(source), len(payload))
    require(native._region_active_leases(int(handle)) == 0, "write-lease")


def imported(native, library, descriptor, size, owner):
    function(library, "vmm_stub_expect", [ctypes.c_uint64, ctypes.c_int, ctypes.c_size_t], None)(descriptor, DEVICE, size)
    return native._region_import_onboard(DEVICE, descriptor, size, owner)


def inventory(identities):
    entries = {}
    for name in os.listdir("/proc/self/fd"):
        try:
            descriptor = int(name)
            status = os.fstat(descriptor)
        except OSError:
            continue
        if (status.st_dev, status.st_ino) in identities:
            entries[name] = {"dev": status.st_dev, "ino": status.st_ino, "size": status.st_size,
                             "sha256": digest(os.pread(descriptor, status.st_size + 1, 0))}
    return entries


def marker(text):
    print(text, file=sys.stderr, flush=True)


def probe(mode, variant, descriptor, size):
    library = ctypes.CDLL(None)
    marker("VMM_PROVENANCE " + json.dumps(check_loaded(library, variant), sort_keys=True))
    if mode == "direct":
        class Location(ctypes.Structure):
            _fields_ = [("id", ctypes.c_uint32), ("type", ctypes.c_int)]
        class Access(ctypes.Structure):
            _fields_ = [("flags", ctypes.c_int), ("location", Location), ("reserved", ctypes.c_uint8 * 12)]
        access = Access(flags=3, location=Location(id=DEVICE, type=1))
        memory = ctypes.create_string_buffer(64)
        target = function(library, "aclrtMemSetAccess",
                          [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(Access), ctypes.c_size_t], ctypes.c_int)
        marker("VMM_PHASE direct-enter")
        target(ctypes.cast(memory, ctypes.c_void_p), 64, ctypes.byref(access), 1)
        raise RuntimeError("grant returned")
    native = importlib.import_module("_task_interface")
    require(Path(native.__file__).suffix == ".so", "compiled-extension")
    marker("VMM_NATIVE " + str(Path(native.__file__).resolve()))
    marker("VMM_PHASE import-enter")
    handle = imported(native, library, descriptor, size, "probe-" + mode)
    marker("VMM_PHASE import-return")
    if mode == "destructor":
        marker("VMM_PHASE destructor-enter")
        del handle
        marker("VMM_PHASE destructor-return")
    else:
        marker("VMM_PHASE explicit-enter")
        native._region_close(int(handle))
        marker("VMM_PHASE explicit-return")
    print("VMM_PROBE_COMPLETE", flush=True)


def agent(variant, descriptors, size, checkpoints, tap_descriptor=-1):
    library = ctypes.CDLL(str(stub_path(variant))) if tap_descriptor >= 0 else ctypes.CDLL(None)
    loaded = check_loaded(library, variant)
    tapped = check_tap(variant) if tap_descriptor >= 0 else None
    tap_library = ctypes.CDLL(None)
    native = importlib.import_module("_task_interface")
    require(Path(native.__file__).suffix == ".so", "compiled-extension")
    identities = {(os.fstat(descriptor).st_dev, os.fstat(descriptor).st_ino) for descriptor in descriptors.values()}
    warm = create_backing("vmm-warmup")
    try:
        os.ftruncate(warm, size)
        handle = imported(native, library, warm, size, "warmup")
        native_write(native, handle, bytes(size))
        require(native_read(native, handle, size) == bytes(size), "warmup-copy")
        native._region_close(int(handle))
        del handle
        require(native._region_take_cleanup_error("warmup") == "", "warmup-cleanup")
    finally:
        try:
            os.fstat(warm)
        except OSError:
            pass
        else:
            os.close(warm)
    if tap_descriptor >= 0:
        function(tap_library, "vmm_tap_init", [ctypes.c_int], None)(tap_descriptor)
    if checkpoints:
        function(library, "vmm_stub_checkpoint_init", [ctypes.c_int, ctypes.c_int], None)(*checkpoints)
    checkpoint = function(library, "vmm_stub_checkpoint", [ctypes.c_uint64] * 3, None)
    handles = {}
    owners = {}
    resources = {}

    def reply(sequence, command, **extra):
        result = {"seq": sequence, "cmd": command, "ok": True, "snapshot": snapshot(library),
                  "inventory": inventory(identities), **extra}
        print(json.dumps(result, sort_keys=True), flush=True)

    reply(0, "ready", provenance=loaded, native=str(Path(native.__file__).resolve()), pid=os.getpid(), tap=tapped)
    sequence = 0
    try:
        for line in sys.stdin:
            request = json.loads(line)
            sequence += 1
            require(request["seq"] == sequence, "request-order")
            command = request["cmd"]
            if tap_descriptor >= 0:
                function(tap_library, "vmm_tap_epoch", [ctypes.c_uint64], None)(sequence)
            slot = request.get("slot", "main")
            extra = {}
            if command == "import":
                require(slot not in handles, "occupied-slot")
                owner = request["owner"]
                require(owner not in owners.values(), "owner-reuse")
                try:
                    handle = imported(native, library, descriptors[request.get("token", "a")], size, owner)
                except RuntimeError as error:
                    extra["exception"] = {"type": type(error).__name__, "message": str(error)}
                    extra["handle"] = None
                else:
                    handles[slot] = handle
                    owners[slot] = owner
                    address = function(library, "vmm_stub_newest_mapping", [], ctypes.c_void_p)()
                    physical = function(library, "vmm_stub_mapping_physical", [ctypes.c_void_p], ctypes.c_void_p)(address)
                    resources[slot] = [int(handle), address, physical]
                    extra.update(handle=int(handle), identity=resources[slot])
                    del handle
            elif command == "close":
                native._region_close(int(handles[slot]))
                checkpoint(3, 0, 0)
                extra["identity"] = resources[slot]
            elif command == "destroy":
                del handles[slot]
                checkpoint(4, 0, 0)
                extra["identity"] = resources.pop(slot)
                del owners[slot]
            elif command == "read":
                extra.update(data=native_read(native, handles[slot], size).hex(), identity=resources[slot])
            elif command == "write":
                payload = bytes.fromhex(request["data"])
                require(len(payload) == size, "payload-size")
                native_write(native, handles[slot], payload)
                extra.update(data=native_read(native, handles[slot], size).hex(), identity=resources[slot])
            elif command in ("read_slice", "write_slice"):
                offset, count = request["offset"], request["count"]
                require(type(offset) is int and type(count) is int and 0 <= offset < size
                        and 0 < count <= size - offset, "spatial-request")
                guard = bytes([0xB7]) * 23
                if command == "write_slice":
                    payload = bytes.fromhex(request["data"])
                    require(len(payload) == count, "spatial-request")
                    initial = guard + payload + guard
                else:
                    initial = guard + bytes([0x6D]) * count + guard
                host = ctypes.create_string_buffer(initial, len(initial))
                pointer = ctypes.addressof(host) + len(guard)
                if command == "write_slice":
                    native._host_vmm_copy_to(int(handles[slot]), offset, pointer, count)
                else:
                    native._host_vmm_copy_from(int(handles[slot]), offset, pointer, count)
                require(native._region_active_leases(int(handles[slot])) == 0, "spatial-lease")
                extra.update(identity=resources[slot], offset=offset, count=count,
                             host_before=initial.hex(), host_after=host.raw.hex(),
                             data=host.raw[len(guard):len(guard) + count].hex(),
                             copy_fault_hits=function(library, "vmm_stub_copy_fault_hits", [], ctypes.c_ulong)())
            elif command == "fault":
                result = function(library, "vmm_stub_fail_once", [ctypes.c_char_p, ctypes.c_ulong], ctypes.c_int)(
                    request["operation"].encode(), request.get("occurrence", 1))
                require(result == 0, "arm-fault")
            elif command == "disable":
                function(library, "vmm_stub_disable_fault", [], None)()
            elif command == "cleanup":
                owner = request["owner"]
                extra["cleanup"] = {
                    "peek": native._region_peek_cleanup_error(owner),
                    "peek_again": native._region_peek_cleanup_error(owner),
                    "take": native._region_take_cleanup_error(owner),
                    "take_again": native._region_take_cleanup_error(owner),
                    "unrelated": native._region_take_cleanup_error("unrelated-" + owner),
                }
            elif command == "recycle":
                target = descriptors["a"]
                os.close(target)
                os.dup2(descriptors["sentinel"], target, inheritable=False)
                extra["recycled"] = target
            elif command == "abi":
                class Location(ctypes.Structure):
                    _fields_ = [("id", ctypes.c_uint32), ("type", ctypes.c_int)]
                class Property(ctypes.Structure):
                    _fields_ = [("handleType", ctypes.c_int), ("allocationType", ctypes.c_int),
                                ("memAttr", ctypes.c_int), ("location", Location), ("reserve", ctypes.c_uint64)]
                class Access(ctypes.Structure):
                    _fields_ = [("flags", ctypes.c_int), ("location", Location), ("reserved", ctypes.c_uint8 * 12)]
                require((ctypes.sizeof(Location), ctypes.sizeof(Property), Property.reserve.offset,
                         ctypes.sizeof(Access)) == (8, 32, 24, 24), "ctypes-layout")
                device = ctypes.c_int(-999)
                context = ctypes.c_void_p()
                granularity = ctypes.c_size_t(0)
                property_value = Property(location=Location(id=DEVICE, type=1))
                require(function(library, "aclrtGetDevice", [ctypes.POINTER(ctypes.c_int)], ctypes.c_int)(
                    ctypes.byref(device)) == 0 and device.value == DEVICE, "device-output")
                require(function(library, "aclrtGetCurrentContext", [ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int)(
                    ctypes.byref(context)) == 0 and context.value, "context-output")
                require(function(library, "aclrtMemGetAllocationGranularity",
                                 [ctypes.POINTER(Property), ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)], ctypes.c_int)(
                    ctypes.byref(property_value), 0, ctypes.byref(granularity)) == 0
                    and granularity.value == os.sysconf("SC_PAGE_SIZE"), "granularity-output")
                extra["abi"] = {"device": device.value, "context": context.value,
                                "granularity": granularity.value, "layouts": [8, 32, 24, 24]}
            elif command == "checkpoint":
                pass
            elif command == "exit":
                require(not handles, "exit-live-handles")
                reply(sequence, command)
                return
            else:
                raise RuntimeError("unknown command " + command)
            reply(sequence, command, **extra)
        raise RuntimeError("unacknowledged EOF")
    finally:
        for handle in list(handles.values()):
            native._region_close(int(handle))
        handles.clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--descriptors", default="{}")
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--checkpoint-fds", default="[]")
    parser.add_argument("--tap-fd", type=int, default=-1)
    parser.add_argument("--probe", choices=("direct", "explicit", "destructor"))
    options = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    descriptors = json.loads(options.descriptors)
    if options.probe:
        probe(options.probe, options.variant, descriptors.get("a"), options.size)
    else:
        agent(options.variant, descriptors, options.size, json.loads(options.checkpoint_fds), options.tap_fd)


if __name__ == "__main__":
    main()
