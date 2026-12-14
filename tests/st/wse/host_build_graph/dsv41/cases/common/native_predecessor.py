# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Explicit native full-layer numerical handoffs, separate from raw run files."""

import hashlib
import json
import subprocess
import uuid
from pathlib import Path

import numpy as np

from .layer_outputs import check

SOURCE_REVISION = "905c503cf3446ca451de3b11add676dc61c4757e"
BACKEND = "simpler-native-wsesim-layer-v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def target_fingerprint(checkout):
    checkout = Path(checkout)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    source = checkout / "tests/st/wse/host_build_graph/dsv41"
    files = {
        str(p.relative_to(checkout)): sha(p)
        for p in sorted(source.rglob("*"))
        if p.is_file() and p.suffix in (".py", ".cpp", ".h", ".hpp")
    }
    dirty = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=checkout, text=True).strip()
    return dict(head=head, branch=branch, dirty_source_sha256=dirty, files=files)


def _decode(raw, dtype, shape):
    if dtype == "bf16":
        values = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
    else:
        values = np.frombuffer(raw, dtype)
    return values.reshape(shape)


def export_layer(
    worker,
    root,
    *,
    layer,
    case,
    fields,
    expected,
    profile,
    topology,
    target,
    provenance=(),
):
    """Read all actual device outputs and publish only after original checks pass.

    fields maps each source output name to {owners,endpoints,storage_dtype}.
    Its ordered owner axis must match the independent golden reference.
    This function never uploads a reference or an intermediate tensor.
    """
    root = Path(root)
    if root.exists():
        raise ValueError("native predecessor output directory must be fresh")
    if profile["hardware"]["core_count"] != 30 or profile["hardware"]["pe_per_core"] != 4:
        raise ValueError("native handoff requires the selected 30-Core/four-PE model")
    if len(topology) != 4 or any(
        v["core_count"] != 30 or v["pe_per_core"] != 4 or not v["core29_accessible"] or not v["core30_rejected"]
        for v in topology
    ):
        raise ValueError("native handoff requires four actually probed Device windows")
    if len({v["device_id"] for v in topology}) != 4:
        raise ValueError("native handoff requires four distinct physical Devices")
    if sha(profile["config"]) != profile["config_sha256"]:
        raise ValueError("native handoff configuration changed")
    if any(sha(path) != digest for path, digest in profile["binaries"].items()):
        raise ValueError("native handoff runtime binary changed")
    if set(fields) != set(expected):
        raise ValueError("native handoff must observe the complete original output set")
    actual, records = {}, {}
    payloads = {}
    for name, field in fields.items():
        ref = expected[name]
        if len(field["endpoints"]) != ref.shape[0] or len(field["owners"]) != ref.shape[0]:
            raise ValueError(f"{name}: original owner axis differs")
        observed, entries = [], []
        for owner, endpoint in zip(field["owners"], field["endpoints"], strict=True):
            size = int(np.prod(ref.shape[1:])) * (
                2 if field["storage_dtype"] == "bf16" else np.dtype(field["storage_dtype"]).itemsize
            )
            if endpoint.nbytes != size:
                raise ValueError(f"{name}[{owner}]: actual byte extent differs")
            host = worker.create_buffer(size)
            try:
                worker.copy_from(host, endpoint.address)
                raw = bytes(host.shm.buf)
            finally:
                worker.release_buffer(host)
            observed.append(_decode(raw, field["storage_dtype"], ref.shape[1:]))
            filename = f"actual/{name}-{owner}.bin"
            payloads[filename] = raw
            entries.append(
                dict(
                    owner=int(owner),
                    file=filename,
                    bytes=size,
                    sha256=hashlib.sha256(raw).hexdigest(),
                    shape=list(ref.shape[1:]),
                    storage_dtype=field["storage_dtype"],
                    device_id=endpoint.device_id,
                    child=endpoint.child,
                    core=endpoint.core,
                    address=endpoint.address.base,
                    backing_identity=repr(endpoint.address.identity),
                    address_space="global" if name == "compressed_pool" else "sram",
                )
            )
        actual[name] = np.stack(observed)
        records[name] = dict(owners=entries, reference=f"reference/{name}.npy")
    checks = check(actual, expected)
    if any(not result["passed"] for result in checks.values()):
        raise ValueError("native predecessor requires every complete original golden check to PASS")
    root.mkdir(parents=True)
    (root / "actual").mkdir()
    (root / "reference").mkdir()
    for path, raw in payloads.items():
        (root / path).write_bytes(raw)
    for name, values in expected.items():
        np.save(root / records[name]["reference"], values, allow_pickle=False)
        records[name]["reference_sha256"] = sha(root / records[name]["reference"])
    manifest = dict(
        backend=BACKEND,
        status="PASS",
        source_revision=SOURCE_REVISION,
        target=target,
        layer=layer,
        case=case,
        run_id=uuid.uuid4().hex,
        topology=topology,
        profile=profile,
        outputs=records,
        comparisons=checks,
        provenance=list(provenance),
    )
    (root / "native-layer.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


class NativeProducer:
    """Strict file-backed numerical handoff reader; it does not create a Worker."""

    def __init__(self, root, layer):
        self.root = Path(root)
        raw = (self.root / "native-layer.json").read_bytes()
        meta = json.loads(raw)
        if (
            meta["backend"] != BACKEND
            or meta["status"] != "PASS"
            or meta["source_revision"] != SOURCE_REVISION
            or meta["layer"] != layer
            or not meta["run_id"]
            or not meta["target"]["head"]
            or len(meta["target"]["dirty_source_sha256"]) != 64
        ):
            raise ValueError("wrong native predecessor identity or acceptance")
        if (
            not meta["outputs"]
            or set(meta["comparisons"]) != set(meta["outputs"])
            or any(not result["passed"] for result in meta["comparisons"].values())
        ):
            raise ValueError("native predecessor requires complete PASS comparisons")
        topology = meta["topology"]
        if (
            len(topology) != 4
            or len({v["device_id"] for v in topology}) != 4
            or any(
                (
                    v["core_count"],
                    v["pe_per_core"],
                    v["core29_accessible"],
                    v["core30_rejected"],
                )
                != (30, 4, True, True)
                for v in topology
            )
        ):
            raise ValueError("native predecessor topology differs")
        profile = meta["profile"]
        if sha(profile["config"]) != profile["config_sha256"] or any(
            sha(path) != digest for path, digest in profile["binaries"].items()
        ):
            raise ValueError("native predecessor runtime evidence changed")
        actual, expected = {}, {}
        for name, output in meta["outputs"].items():
            ref = self._file(output["reference"])
            if sha(ref) != output["reference_sha256"]:
                raise ValueError("native predecessor reference changed")
            expected[name] = np.load(ref, allow_pickle=False)
            values = []
            for entry in output["owners"]:
                path = self._file(entry["file"])
                payload = path.read_bytes()
                if len(payload) != entry["bytes"] or sha(path) != entry["sha256"]:
                    raise ValueError("native predecessor actual output changed")
                if entry["device_id"] != topology[entry["child"]]["device_id"] or not 0 <= entry["core"] < 30:
                    raise ValueError("native predecessor output physical owner differs")
                values.append(_decode(payload, entry["storage_dtype"], entry["shape"]))
            actual[name] = np.stack(values)
        checks = check(actual, expected)
        if checks != meta["comparisons"] or any(not v["passed"] for v in checks.values()):
            raise ValueError("native predecessor numerical evidence differs")
        self.meta = dict(dsv41_layer=layer, predecessor_outputs=meta["provenance"])
        self.layer, self.run_id = layer, meta["run_id"]
        self.digest, self.reads = hashlib.sha256(raw).hexdigest(), []
        self.outputs = meta["outputs"]
        if (
            hashlib.sha256(json.dumps(meta["target"]["files"], sort_keys=True).encode()).hexdigest()
            != meta["target"]["dirty_source_sha256"]
        ):
            raise ValueError("native predecessor source file ledger differs")

    def _file(self, relative):
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("native predecessor file escapes its run")
        return path

    def read(self, name, owner, dtype, shape):
        entries = self.outputs[name]["owners"]
        entries = entries if owner != 2**32 - 1 else entries[:1]
        entry = next(v for v in entries if v["owner"] == owner or owner == 2**32 - 1)
        raw = self._file(entry["file"]).read_bytes()
        if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError("native predecessor actual output changed before read")
        reference = self.outputs[name]
        if sha(self._file(reference["reference"])) != reference["reference_sha256"]:
            raise ValueError("native predecessor reference changed before read")
        # Consumer dtype describes a raw byte view, including page tables and BF16 bits.
        value = np.frombuffer(raw, dtype).copy().reshape(shape)
        self.reads.append(
            dict(
                layer=self.layer,
                tensor=name,
                block=owner,
                owner=entry["owner"],
                address=entry["address"],
                bytes=entry["bytes"],
                path=str(self._file(entry["file"])),
                sha256=entry["sha256"],
                execution_sha256=self.digest,
                backend=BACKEND,
                run_id=self.run_id,
            )
        )
        return value

    def rows(self, name, cap):
        entries = self.outputs[name]["owners"]
        rows = np.stack([self.read(name, e["owner"], "<i4", (cap + 1,)) for e in entries])
        counts = rows[:, 0]
        if len(rows) != 8:
            raise ValueError("native selection needs eight original token roots")
        for row, count in zip(rows[:, 1:], counts, strict=True):
            if (
                not 0 <= count <= cap
                or np.any(row[:count] < 0)
                or len(np.unique(row[:count])) != count
                or np.any(row[count:] != -1)
            ):
                raise ValueError("native selection count, IDs or padding differ")
        return rows[:, 1:], counts
