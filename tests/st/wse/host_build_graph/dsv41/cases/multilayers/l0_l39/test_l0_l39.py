# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Short-history backbone, one EP rank and one launch for all forty layers."""

import hashlib
import json
import os
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L0_L39_CONFIG, build_profile, digest
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_history import fixture, with_index_history
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39.golden import Reference, make_inputs
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39.sram import audit_receivers, audit_sram
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25.golden import nrms
from tests.st.wse.host_build_graph.dsv41.common.deployment import LI_GROUPS
from tests.st.wse.host_build_graph.dsv41.common.fixed_global_regions import native_span
from tests.st.wse.host_build_graph.dsv41.common.host_binding import same_span
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.multilayers.l0_l39 import program
from tests.st.wse.host_build_graph.dsv41.multilayers.l0_l39.program import deploy, schedule

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _handoff(previous, current):
    operands = current.stages["front"]["hc"]["operands"]
    engram = current.stages.get("engram")
    for rank, (x, pre) in enumerate(zip(previous.outputs["x"], previous.outputs["pre_mix"], strict=True)):
        assert native_span(operands[rank][1]) == (pre.address.base, pre.nbytes)
        if engram is not None and not engram.all_masked:
            assert engram.residual[rank] is x
            x = engram.outputs["y"][rank]
        assert native_span(operands[rank][0]) == (x.address.base, x.nbytes)


def _check_reuse(model, step, layer):
    """Short histories have identical IDs across generations. Check the actual readers."""
    fa = layer.stages["attention"]
    homes = model.caches[step.cache].main_cache["pool"]["home_tensors"]
    tasks = fa["tasks"]
    assert tasks.tensor(tasks.tensor_count() - 1) == homes[0], step

    scan = model.scans[step.selection]
    if step.family == "c1_reuse":
        expected = scan.outputs["selection_fa"]
        assert fa["endpoints"].keys() == expected.keys()
        for key, row in fa["endpoints"].items():
            assert same_span(row["selection"], expected[key]), (step, key)
    else:
        readers = set()
        for (token, half, lane), row in fa["plans"].bindings.items():
            source = row["source"]
            if source is None:
                continue
            expected = scan.outputs["selection_fa"][token, half, lane]
            # K134 binds the live prefix of the published header, so compare spans instead of object identity.
            live = 4 * (scan.frames[token, 0].count + 1)
            assert (source.device_id, source.child, source.core) == (
                expected.device_id,
                expected.child,
                expected.core,
            ), (step, token, half, lane)
            assert (source.address.base, source.nbytes) == (expected.address.base, live), (step, token, half, lane)
            readers.add(token)
        assert readers == set(range(8)), step


def _owner_norm(y, gamma):
    """HC Norm sums two 32-lane halves per owner, then the 80 owners in rank order."""
    halves = (y * y).reshape(8, 80, 2, 32)
    sums = np.add.accumulate(halves, axis=-1)[..., -1]
    total = np.add.accumulate(sums[:, :, 0] + sums[:, :, 1], axis=1)[:, -1:]
    inverse = np.float32(1) / np.sqrt(total * np.float32(1 / 5120) + np.float32(1e-20))
    return bf16((y * inverse) * gamma)


def _matched_reference(local, step, layer, inp, remote):
    """Mirror the SWA/C2 front reduction only on the post-run pass. Preserve the CPU recurrence."""
    if step.layer >= 20:
        return local.advance(step, inp, remote)[1], None

    norms = []
    hc = layer_math.hc_pre_rms if step.family == "swa" else layer_math._recipes_hc_pre_rms
    front_gamma = inp.front[0][3]

    def with_owner_norm(x, pre, fn, gamma, *args, **kwargs):
        mix = hc(x, pre, fn, gamma, *args, **kwargs)
        if gamma is front_gamma:
            norm = _owner_norm(mix["y"], gamma)
            norms.append((mix["norm"], norm))
            mix["norm"] = norm
        return mix

    # Only the attention input uses the front gamma.
    prior = local.boundary, local.cache
    with patch.object(layer_math, hc.__name__, with_owner_norm):
        _, expected = local.advance(step, inp, remote)
    ((original, norm),) = norms
    shards = layer.stages["front"]["hc"].output_endpoints["norm"]
    actual = np.concatenate([read(layer.worker, shards[i], "bf16", (8, 64)) for i in range(80)], axis=1)
    np.testing.assert_array_equal(actual, norm, err_msg=f"L{step.layer} HC Norm")
    if np.array_equal(original, norm):
        return expected, None
    # Keep the unmodified reference result visible when a BF16 midpoint is crossed.
    baseline = Reference()
    baseline.boundary, baseline.cache = prior
    return expected, baseline.advance(step, inp, remote)[1]


def _check(step, layer, expected, independent, baseline=None):
    def collect(name, dtype, shape):
        return np.stack([read(layer.worker, ep, dtype, shape) for ep in layer.outputs[name]])

    x = collect("x", "bf16", (32, 64))
    pre = collect("pre_mix", "<f4", (8, 4))
    choices = collect("selected", "<i4", (6,))
    assert x.shape == (80, 32, 64) and pre.shape == (80, 8, 4)
    assert np.isfinite(x).all() and np.isfinite(pre).all()
    assert np.array_equal(pre, np.broadcast_to(pre[0], pre.shape))
    ids_ok = None
    if step.family in ("c1_full", "c1_reindex", "c2_full"):
        ids_ok = True
        roots = tuple(layer.outputs["selected_positions"][group[0]] for group in LI_GROUPS)
        for root, ids in zip(roots, expected["ids"], strict=True):
            header = read(layer.worker, root, "<i4", (513,))
            ids_ok &= bool(header[0] == len(ids) and np.array_equal(header[1 : 1 + len(ids)], ids))
    owner_errors = np.array([nrms(actual, ref) for actual, ref in zip(x, expected["x"], strict=True)])
    worst_owner = int(owner_errors.argmax())
    max_owner_nrms = float(owner_errors[worst_owner])
    pre_error = float(nrms(pre[0], expected["pre_mix"]))
    gate_ok = np.array_equal(choices, expected["choices"])
    pre_ok = np.allclose(pre[0], expected["pre_mix"], atol=0.002, rtol=0.012)
    chain_error = float(nrms(x, independent["x"]))
    assert np.isfinite(chain_error)
    report = dict(
        layer=step.layer,
        family=step.family,
        output_sha256=hashlib.sha256(x.tobytes() + pre.tobytes() + choices.tobytes()).hexdigest(),
        x_nrms=float(nrms(x, expected["x"])),
        max_owner_nrms=max_owner_nrms,
        worst_owner=worst_owner,
        pre_nrms=pre_error,
        chain_nrms=chain_error,
        choices=gate_ok,
        ids=ids_ok,
        passed=bool(ids_ok is not False and gate_ok and max_owner_nrms <= 0.008 and pre_error <= 0.008 and pre_ok),
    )
    if baseline is not None:
        report["unsharded_x_nrms"] = float(nrms(x, baseline["x"]))
        report["unsharded_pre_nrms"] = float(nrms(pre[0], baseline["pre_mix"]))
    return report, (x.reshape(80, 8, 4, 64).transpose(1, 2, 0, 3).reshape(8, 4, 5120), pre[0])


def _long_history(step, root):
    inp = make_inputs(step, root)
    if step.layer >= 20:
        # Keep the private sliding window. Extend only the compressed history past TopK.
        inp.options["index_start"] = 640
        table = np.array([4, 0, 3, 2, 5, 1], dtype="<u4")
        pool = np.tile(inp.attention["pool"], (3, 1))
        pool[:, :256] = np.random.default_rng(step.layer).integers(0, 256, (768, 256), dtype="u1")
        inp.attention.update(pool=pool, table=table if step.layer == 20 else table[::-1].copy())
        if inp.index is not None:
            history = fixture(inp.options["index_seed"], 1, 640)
            inp.index.update(history=history, main_page_table=table.tolist(), external_pool_slots=len(pool))
            inp = with_index_history(inp)
    return inp


@pytest.fixture(scope="module")
def wse_backbone_profile(tmp_path_factory):
    selected = os.environ.get("DSV41_PROFILE")
    if selected:
        profile = json.loads(Path(selected).read_text())
        if profile.get("config_sha256") == digest(L0_L39_CONFIG):
            for path, sha in profile["binaries"].items():
                if digest(path) != sha:
                    raise ValueError("selected runtime binary differs from its recorded SHA256: " + path)
            return profile
    root = tmp_path_factory.mktemp("dsv41-l0-l39-144core")
    return build_profile(L0_L39_CONFIG, root)


@pytest.fixture
def wse_backbone_worker(st_platform, st_device_ids, wse_backbone_profile):
    previous = RuntimeBuilder._LIB_DIR
    worker = None
    try:
        RuntimeBuilder._LIB_DIR = Path(wse_backbone_profile["lib_dir"])
        worker = Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")
        worker.init()
        assert worker.device_memory().get_base_addr(coreid=143).nbytes == (160 << 20) - (2 << 20)
        yield worker
    finally:
        try:
            if worker is not None:
                worker.close()
        finally:
            RuntimeBuilder._LIB_DIR = previous


def test_selection_generations(wse_backbone_worker, st_device_ids, tmp_path):
    """Use real rescans and inspect the KV records fetched by L37 on both halves of every head."""
    # Include SWA and C2 Full to supply the other branches of the compiled root.
    steps = tuple(schedule()[i] for i in (0, 2, 20, 24, 36, 37))
    remote = np.zeros((8, 3, 5120), np.float32)
    samples = ((_long_history(s, tmp_path / f"l{s.layer}"), remote) for s in steps)
    worker = wse_backbone_worker
    with (
        patch.object(program, "schedule", return_value=steps),
        deploy(worker, samples, device_ids=st_device_ids, build_dir=tmp_path / "build") as model,
    ):
        audit_sram(model, L0_L39_CONFIG)
        main = model.caches[20].main_cache
        pool = main["pool"]
        source = Endpoint(pool["addresses"][0], pool["nbytes"], 0, 0, st_device_ids[0])
        values = read(worker, source, "u1", pool["shape"])
        table = main["table"]
        readers = model.layers[-1].stages["attention"]["endpoints"]

        def records(layer, owner):
            root = model.scans[layer].output_addresses["selected_positions"][owner]
            header = read(worker, root, "<i4", (513,))
            ids = header[1:]
            assert header[0] == len(np.unique(ids)) == 512
            assert np.all((0 <= ids) & (ids < len(values)))
            return values[table[ids // 128] * 128 + ids % 128]

        for token, group in enumerate(LI_GROUPS):
            latest = records(36, group[0])
            assert not np.array_equal(latest, records(24, group[0]))
            for half in range(2):
                for lane, expected in enumerate(np.split(latest, 4), start=1):
                    ep = readers[token, half, lane]["records"]
                    np.testing.assert_array_equal(read(worker, ep, "u1", expected.shape), expected)


def test_backbone(wse_backbone_worker, st_device_ids, tmp_path):
    steps = schedule()
    assert len(steps) == 40
    assert [s.layer for s in steps] == list(range(40))
    assert [s.family for s in steps[:2]] == ["swa", "swa"]
    for source in (2, 8, 14):
        group = steps[source : source + 6]
        assert [s.family for s in group] == ["c2_full"] + ["c2_reuse"] * 5
        assert all(s.cache == s.selection == source for s in group)
    for source in (20, 24, 28, 32, 36):
        group = steps[source : source + 4]
        assert [s.family for s in group] == ["c1_full" if source == 20 else "c1_reindex"] + ["c1_reuse"] * 3
        assert all(s.cache == 20 and s.selection == source for s in group)

    root = Path(os.environ.get("DSV41_MULTI_WORK", str(tmp_path))) / "l0_l39"
    root.mkdir(parents=True, exist_ok=True)
    worker = wse_backbone_worker
    sequential, local = Reference(), Reference()
    inputs = []
    records = []

    def samples():
        # An independent recurrence provides the missing EP ranks once, before launch.
        for step in steps:
            inp = make_inputs(step, root / f"l{step.layer}")
            if step.cache is not None and step.cache != step.layer:
                assert not np.array_equal(inp.attention["table"], inputs[step.cache][0].attention["table"])
            remote, expected = sequential.advance(step, inp)
            inputs.append((inp, remote, expected))
            yield inp, remote

    start = monotonic()
    with (
        patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit,
        deploy(
            worker, samples(), device_ids=st_device_ids, build_dir=root / "build", dispatch_dir=root / "dispatch"
        ) as model,
    ):
        assert model.run.finalized
        submit.assert_called_once()
        assert len(model.layers) == 40 and len(model.peak_bytes) == 120
        assert set(model.caches) == {2, 8, 14, 20}
        assert set(model.scans) == {2, 8, 14, 20, 24, 28, 32, 36}
        receivers = audit_receivers(root / "dispatch", model)
        summary = dict(
            receivers=receivers,
            submissions=submit.call_count,
            elapsed=monotonic() - start,
            sram_bound=max(model.peak_bytes.values()),
            fixed_and_runtime=(160 << 20) - model.application_bytes,
            **audit_sram(model, L0_L39_CONFIG),
        )
        (root / "summary.json").write_text(json.dumps(summary) + "\n")
        # Read only after the unique terminal wait. A second CPU pass consumes each
        # observed input with the exact same external returns as the native program.
        with (root / "layers.jsonl").open("w") as log:
            for step, layer, (inp, remote, independent) in zip(model.steps, model.layers, inputs, strict=True):
                if step.layer:
                    _handoff(model.layers[step.layer - 1], layer)
                if step.family.endswith("_reuse"):
                    _check_reuse(model, step, layer)
                expected, baseline = _matched_reference(local, step, layer, inp, remote)
                record, local.boundary = _check(step, layer, expected, independent, baseline)
                print(json.dumps(record, allow_nan=False), file=log, flush=True)
                records.append(record)
    assert not worker._fixed_allocations
    assert all(row["passed"] for row in records), [row for row in records if not row["passed"]]
