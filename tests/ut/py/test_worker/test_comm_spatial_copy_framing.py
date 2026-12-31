import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HARNESS = Path(__file__).resolve().parents[3] / "vmm_stub"
EXPECTED = (
    "import_clean", "close_clean", "stub_armed", "abi_surface", "native_grant_sensitivity",
    "acquisition_rollback", "live_sibling_recovery", "shared_backing_visibility", "fd_ownership",
    "cross_process_lifetime", "oracle_negative_controls", "resource_history_equivalence", "parent_isolation",
)
REFERENCE = {
    "abi_witness.py": "86dfe041cdb8828be447b58990f894e125a71b26aa3518e7ca711b4d2c896aff",
    "agent.py": "915b2c1588d08d4d105c64acfe14af07cd79cfd53d0b09a81c176dc68b122a61",
    "driver.py": "6c262188069856a5377e78fba38835be36de47ce0583a2d50190d3d32f36edb2",
    "protocol.py": "018f27f4df5a38a331c7b076fc27b918f2bed02983f4b15f195c75744f6e3531",
}


def test_spatial_reference_guards_and_exact_native_subrange_join():
    previous_path, previous_bytecode = list(sys.path), sys.dont_write_bytecode
    sys.path.insert(0, str(HARNESS))
    sys.dont_write_bytecode = True
    descriptors = [os.open(__file__, os.O_RDONLY), os.open(__file__, os.O_RDONLY)]
    try:
        checks = runpy.run_path(str(HARNESS / "spatial_copy.py"))
        backings = SimpleNamespace(size=8192, descriptors=dict(zip(("a", "b"), descriptors)))
        checks["self_tests"](backings)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)
        sys.path[:] = previous_path
        sys.dont_write_bytecode = previous_bytecode


@pytest.mark.parametrize("variant", ("short", "overwide"))
def test_exact_inherited_complete_workload_survives_partial_copy_mutant(variant):
    replay = HARNESS / ".build" / ("inherited_" + variant)
    for name, expected_hash in REFERENCE.items():
        assert hashlib.sha256((HARNESS / "inherited" / name).read_bytes()).hexdigest() == expected_hash
        assert (replay / name).read_bytes() == (HARNESS / "inherited" / name).read_bytes()
    for path in HARNESS.glob("*.py"):
        if path.name not in REFERENCE:
            assert (replay / path.name).read_bytes() == path.read_bytes()
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", VMM_STAGE=str(HARNESS.parents[1]))
    environment.pop("LD_PRELOAD", None)
    result = subprocess.run([sys.executable, str(replay / "driver.py")], capture_output=True,
                            text=True, env=environment, timeout=900)
    records = [line.split()[1:] for line in result.stdout.splitlines() if line.startswith("VMM_STUB ")]
    assert result.returncode == 0, (result.returncode, result.stderr)
    assert records == [[name, "PASS"] for name in EXPECTED], (records, result.stderr)
    evidence = replay / ".build/evidence.jsonl"
    last = None
    copies = 0
    with evidence.open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["kind"] == "abi-native-return" and event["op"] == 7:
                assert event["size"] == os.sysconf("SC_PAGE_SIZE") * 2
                copies += 1
            if event["kind"] == "matrix-complete":
                last = event
    assert copies > 0 and last is not None and all(last["results"].values())
    summary = {"kind": "inherited-copy-survival", "variant": variant, "reference_eid": "e000026",
               "reference_sha256": REFERENCE, "records": records, "native_copy_records": copies,
               "complete_native_workload": True, "spatial_fault_reached": False,
               "reason": "Exact inherited agent only issues complete-buffer copies; mutants activate only on partial writes.",
               "evidence_path": str(evidence), "evidence_sha256": hashlib.sha256(evidence.read_bytes()).hexdigest()}
    with (HARNESS / ".build/evidence.jsonl").open("a") as stream:
        stream.write(json.dumps(summary, sort_keys=True) + "\n")
