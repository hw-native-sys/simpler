# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import hashlib
import json
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.common.workspace import current_workspace
from tests.st.wse.host_build_graph.dsv41.reference.contracts import LI_GROUPS
from tests.st.wse.host_build_graph.dsv41.reference.generated_inputs import generated
from tests.st.wse.host_build_graph.dsv41.reference.predecessor_status import accepted_for_handoff

EXTERNAL = 2**32 - 1
NAMES = {2: "l2_c2_full", 3: "l3_c2_reuse", 20: "l20_c1_full", 24: "l24_c1_reindex", 25: "l25_c1_reuse"}


class Producer:
    def __init__(self, base, layer):
        name = NAMES[layer]
        root = base / "layers" / name / "run"
        self.root = root if (root / "verification.json").is_file() else root / name
        self.application_dir = root.parent / "application"
        verification = (self.root / "verification.json").read_bytes()
        execution = (self.root / "execution.json").read_bytes()
        report = json.loads(verification)
        data = json.loads(execution)
        self.meta = data["scene"]["application_meta"]
        if (
            not accepted_for_handoff(self.root, report, execution)
            or self.meta.get("dsv41_layer") != layer
            or len(data["scene"]["launch_plan"]["cores"]) != 120
            or Path(report["application"]).parts[-4:] != ("examples", "dsv41", "layers", name)
        ):
            raise ValueError(f"wrong or unverified 120-core predecessor: {self.root}")
        self.layer = layer
        self.digest = hashlib.sha256(execution).hexdigest()
        self.exact_rules = {
            r["name"]: r
            for r in self.meta["final_comparisons"]
            if "file" in r and not any(k in r for k in ("tolerance", "max_nrms", "round_bf16"))
        }
        self.checked_references = {}
        self.outputs = {
            (v["tensor_name"], v.get("block", v["owner"])): v for v in data["outputs"] if "tensor_name" in v
        }
        self.reads = []

    def read(self, name, owner, dtype, shape):
        view = self.outputs[name, owner]
        path = self.root / view["file"]
        raw = path.read_bytes()
        if len(raw) != view["bytes"]:
            raise ValueError(f"truncated {name} on {self.root}")
        # Recheck the producer's signed exact-byte boundary while reading it. The
        # bytes bound to the consumer always come from the completed device output.
        rule = self.exact_rules[name]
        if name not in self.checked_references:
            recorded = Path(rule["file"])
            # --prepared stores references in the application directory. Named
            # runs store them alongside their own initialization.
            candidates = (
                self.root / recorded.name,
                self.root / "initialization" / recorded.name,
                self.application_dir / recorded.name,
            )
            ref = next(
                (p for p in candidates if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == rule["sha256"]),
                None,
            )
            if ref is None:
                raise ValueError(f"missing producer reference {recorded.name}")
            self.checked_references[name] = np.load(ref, mmap_mode="r", allow_pickle=False)
        expected = self.checked_references[name][(rule["blocks"] if "blocks" in rule else rule["owners"]).index(owner)]
        if raw != expected.tobytes():
            raise ValueError(f"changed device output at {path}")
        self.reads.append(
            dict(
                layer=self.layer,
                tensor=name,
                block=owner,
                owner=view["owner"],
                address=view["address"],
                bytes=len(raw),
                path=str(path),
                sha256=hashlib.sha256(raw).hexdigest(),
                execution_sha256=self.digest,
            )
        )
        return np.frombuffer(raw, dtype).copy().reshape(shape)

    def rows(self, name, cap):
        data = np.stack([self.read(name, g[0], "<i4", (cap + 1,)) for g in LI_GROUPS])
        n = data[:, 0]
        for row, count in zip(data[:, 1:], n):
            if (
                not 0 <= count <= cap
                or np.any(row[:count] < 0)
                or len(np.unique(row[:count])) != count
                or np.any(row[count:] != -1)
            ):
                raise ValueError(f"invalid {name} length/padding on {self.root}")
        return data[:, 1:], n


def private_window_and_cache(inp, layer, cache_layer):
    opts = inp.options
    root = generated(f"window-{layer}")
    opts["rotated_cache_by_layer"] = {str(layer): str(root)}

    base = current_workspace().predecessors
    if base is None:
        raise ValueError("L25 requires an explicit genuine L20/L24 predecessor directory")
    cache = Producer(base, cache_layer)
    pool = cache.read("compressed_pool", EXTERNAL, "u1", (-1, 320))
    table = cache.read("compressed_pages", 0, "<u4", (-1,))
    if not np.array_equal(table, inp.attention["table"]):
        raise ValueError("predecessor and consumer compressed page mappings differ")
    incoming = dict(pool=pool, table=table)
    return base, cache, incoming


def bind_selection(inp, base, cache, incoming, id_layer):
    ids = cache if id_layer == cache.layer else Producer(base, id_layer)
    if ids is not cache:
        provenance = ids.meta.get("predecessor_outputs", [])
        if not any(v["tensor"] == "compressed_pool" and v["execution_sha256"] == cache.digest for v in provenance):
            raise ValueError("selection and cache belong to different L20 executions")
    positions, counts = ids.rows("selected_positions", 512)
    incoming["ids"] = [row[:n] for row, n in zip(positions, counts)]
    if ids is not cache:
        cache.reads.extend(ids.reads)
    incoming["provenance"] = cache.reads
    inp.incoming = incoming
