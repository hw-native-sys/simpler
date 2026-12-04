from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CASES = (
    "import_clean", "close_clean", "stub_armed", "abi_surface", "native_grant_sensitivity",
    "acquisition_rollback", "live_sibling_recovery", "shared_backing_visibility", "fd_ownership",
    "cross_process_lifetime", "oracle_negative_controls", "resource_history_equivalence",
    "native_copy_rejection_noninterference", "native_copy_error_completion", "parent_isolation",
)

VARIANTS = ("normal", "import_map", "close_unmap", "private", "no_dup", "wrong_close", "leak",
            "release_forget", "shadow_alias", "checkpoint_decoy", "short_partial", "overwide_partial")
TRIPWIRE = "VMM_STUB_MEMSETACCESS_TRIPWIRE_64b7560b1"
DEVICE = 3
OPERATIONS = ("import", "reserve", "map", "unmap", "release", "free")


class Discrepancy(RuntimeError):
    def __init__(self, code, detail=""):
        self.code = code
        super().__init__(code + (": " + str(detail) if detail else ""))


def require(condition, code, detail=""):
    if not condition:
        raise Discrepancy(code, detail)


def function(library, name, arguments, result):
    target = getattr(library, name)
    target.argtypes = arguments
    target.restype = result
    return target


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stub_path(variant):
    require(variant in VARIANTS, "unknown-variant")
    return HERE / ".build" / variant / "libascendcl.so"


def provenance(variant):
    selected = stub_path(variant).resolve()
    return {"variant": variant, "library": str(selected), "sha256": digest(selected.read_bytes()),
            "identity": "simpler-vmm-stub-64b7560b1-relay-" + variant,
            "symbols": {name: str(selected) for name in
                        ("vmm_stub_identity", "aclrtMapMem", "aclrtUnmapMem", "aclrtMemSetAccess")}}


def check_loaded(library, variant):
    class DlInfo(ctypes.Structure):
        _fields_ = [("filename", ctypes.c_char_p), ("base", ctypes.c_void_p),
                    ("symbol", ctypes.c_char_p), ("address", ctypes.c_void_p)]
    dladdr = function(ctypes.CDLL("libdl.so.2"), "dladdr", [ctypes.c_void_p, ctypes.POINTER(DlInfo)], ctypes.c_int)
    expected = provenance(variant)
    for name in expected["symbols"]:
        info = DlInfo()
        require(dladdr(ctypes.cast(getattr(library, name), ctypes.c_void_p), ctypes.byref(info)), "dladdr")
        require(str(Path(os.fsdecode(info.filename)).resolve()) == expected["library"], "loaded-path", name)
    require(function(library, "vmm_stub_identity", [], ctypes.c_char_p)().decode() == expected["identity"],
            "loaded-identity")
    return expected


def snapshot(library):
    attempts = function(library, "vmm_stub_attempt_trace", [], ctypes.c_char_p)().decode()
    successes = function(library, "vmm_stub_trace", [], ctypes.c_char_p)().decode()
    return {"attempts": attempts.split(",") if attempts else [],
            "successes": successes.split(",") if successes else [],
            "errors": function(library, "vmm_stub_errors", [], ctypes.c_ulong)(),
            "hits": function(library, "vmm_stub_fault_hits", [], ctypes.c_ulong)(),
            "resources": [function(library, "vmm_stub_resources", [ctypes.c_char_p], ctypes.c_ulong)(kind)
                          for kind in (b"physical", b"reservation", b"mapped")]}


def transition(before, after, attempts, successes=None, errors=0, hits=0, resources=(0, 0, 0)):
    expected = {"attempts": before["attempts"] + list(attempts),
                "successes": before["successes"] + list(attempts if successes is None else successes),
                "errors": before["errors"] + errors, "hits": before["hits"] + hits,
                "resources": list(resources)}
    require(after == expected, "resource-transition", {"expected": expected, "observed": after})


def check_identity(actual, expected):
    for identity in (actual, expected):
        require(isinstance(identity, (list, tuple)) and len(identity) == 3
                and all(type(value) is int and value > 0 for value in identity), "resource-identity")
    require(actual == expected, "resource-identity")


def check_bytes(actual, expected):
    require(actual == expected, "external-bytes", {"expected": digest(expected), "observed": digest(actual)})


def check_ack(record, sequence, command):
    require(type(sequence) is int and sequence >= 0 and isinstance(record, dict)
            and type(record.get("seq")) is int and record["seq"] == sequence
            and record.get("cmd") == command, "peer-ack-order")
    require(record.get("ok") is True, "peer-operation", record.get("error"))
    require(isinstance(record.get("snapshot"), dict) and isinstance(record.get("inventory"), dict),
            "peer-ack-malformed")


def validate_report(text, returncode, registry=CASES):
    require(returncode == 0, "report-interrupted")
    records = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("VMM_STUB"):
            continue
        match = re.fullmatch(r"VMM_STUB ([a-z_]+) (PASS|FAIL)", line)
        require(match is not None, "report-malformed")
        records.append(match.groups())
    names = [name for name, status in records]
    require(len(names) == len(set(names)), "report-duplicate")
    require(set(names) == set(registry) and len(names) == len(registry), "report-registry")
    return all(status == "PASS" for name, status in records)


def reject(callable_check, expected_code):
    try:
        callable_check()
    except Discrepancy as error:
        require(error.code == expected_code, "wrong-rejection", str(error))
        return
    raise Discrepancy("control-accepted", expected_code)
