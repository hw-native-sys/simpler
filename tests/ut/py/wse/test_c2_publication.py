# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise C2 publication and K admission with direct WSE Run completion."""

from contextlib import ExitStack, nullcontext
from threading import Condition, RLock
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest
from simpler.callable_identity import CallableHandle
from simpler.device_memory import FixedDeviceMemory
from simpler.task_interface import RunPreparationRefused, TaskArgs
from simpler.worker import RunHandle, RunReclamationUnconfirmed, Worker
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.common.communication.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.c2_compressor import program as c2
from tests.st.wse.host_build_graph.dsv41.operators.indexer_k import program as k
from tests.st.wse.host_build_graph.dsv41.operators.indexer_k.program import validate_latent_k64

DEVICES = (3,)
LABELS = (1, 0, 34, 3, 4, 5, 6, 7)


class Boundary:
    def __init__(self):
        self.level = 2
        self._fixed_memory_lock = RLock()
        self._bound_input_ranges = set()
        self._fixed_write_leases = {}
        self._release_fixed_inputs = Mock()
        self._hierarchical_start_cv = Condition()
        self._ordered_cleanup_error = None
        self._accepted_run_handles = set()
        self._config = dict(platform="wsesim", runtime="host_build_graph", device_id=DEVICES[0])
        self.device_memory = Mock(return_value=Mock(spec=FixedDeviceMemory))
        self.programs = {}
        self.submits = 0
        self.rejection = None
        self._source_context_failed = False
        self.entry = CallableHandle("sha256:" + "0" * 64, "CHIP_CALLABLE", "LOCAL_CHIP")
        self._submission_lease = nullcontext
        self.copy_to = Mock(side_effect=AssertionError("invalid K64 input reached H2D"))

    def _submit_locked(self, handle, args, config, *, before_l2_launch):
        before_l2_launch(set(args.identities()), {})
        self.submits += 1
        if self.rejection is not None:
            raise self.rejection
        run = Mock(spec=RunHandle, _cleanup_published=False, _finalization_abandoned=False)
        run.finalized = False
        run._error = None
        run.interrupted = False

        def wait(timeout=None):
            assert timeout is None
            if run.interrupted:
                run.interrupted = False
                raise TimeoutError("interrupted wait")
            if not run.finalized:
                run._cleanup_published = run._error is None
                run.finalized = True
            if run._error is not None:
                raise run._error

        run.wait.side_effect = wait
        return run


def _binding(worker: Boundary) -> SramBinding:
    # The double implements the Worker protocol used by the real SRAM batch.
    return SramBinding(cast(Worker, worker))


def _producer(worker):
    # Eight states lie within eight kg fields. Each latent has a second, unused 512-byte half.
    fields = {}
    writes = []
    for rank in range(8):
        child = 0
        for field, at, width in (("latent", 0, 1024), ("state", 2048, 512)):
            address = SimpleNamespace(base=8192 * (rank + 1) + at, nbytes=width)
            fields[rank, field] = Endpoint(address, width, child, 30 * (rank % 4) + rank // 4, DEVICES[0])
        writes.append(k.region("latent", fields[rank, "latent"].address, 512))
        writes.append(k.Region("kg", (fields[rank, "state"].address.base - 512,), 2048))
    root = TaskArgs()
    for index in range(c2.SCALARS + 10):
        root.add_scalar(int(index == 2))
    with _binding(worker) as batch:
        producer = c2.Deployment(
            batch=batch,
            device_ids=DEVICES,
            placement=(),
            roles=(),
            frames=(),
            fields=fields,
            options=dict(owners=tuple(range(8)), main=False, batches=1),
            arguments=root,
            writer_masks=(),
            indirect=(),
            source_bindings=(),
            cache=None,
            pool_updates=(),
            writes=tuple(writes),
            metadata=dict(permit=None, generation=None, revision=0),
        )

        producer.image = k.CacheGeneration(worker, (k.Region("C2 weight", (512,), 128),), batch=batch)
        batch.callback(producer.image.close)
        producer.original = producer._signature()
    return producer


def _issued(producer):
    run = producer.launch(producer.worker.entry)
    run.wait()
    return run, producer.resident_outputs(run)["latent_k64"]


def _reject_before_k(worker, source):
    prior = worker.submits
    key = k.index_key_arguments(
        (np.zeros((128, 512), "<f4"), np.ones(128, "<f4"), np.zeros((4, 32, 2), "<f4")),
        np.zeros((128, 128), "<u2"),
        rows=4,
    )
    with pytest.raises(ValueError, match="generation|publication"):
        k.prepare(worker, dict(key, latent_k64=source), device_ids=DEVICES)
    assert worker.submits == prior
    worker.copy_to.assert_not_called()


@pytest.mark.parametrize("replay", [False, True])
def test_old_c2_descriptor_cannot_be_reissued_or_bound_to_k(replay):
    worker = Boundary()
    first = _producer(worker)
    run, old = _issued(first)
    validate_latent_k64(worker, old, 120, DEVICES)
    second = first if replay else _producer(worker)
    _, current = _issued(second)
    assert old["addresses"][0].base == current["addresses"][0].base
    _reject_before_k(worker, old)
    with pytest.raises(ValueError, match="generation|completion"):
        first.resident_outputs(run)
    validate_latent_k64(worker, current, 120, DEVICES)


@pytest.mark.parametrize("rank, offset", [(0, 0), (7, 511)])
def test_one_byte_replacement_and_legal_replay(rank, offset):
    worker = Boundary()
    producer = _producer(worker)
    run, old = _issued(producer)
    base = old["addresses"][rank].base
    generation = old["publication"].generation
    k.require_disjoint((*generation.regions, k.Region("tail", (base + 512,), 1)))
    validate_latent_k64(worker, old, 120, DEVICES)
    writes = [k.Region("changed byte", (base + offset,), 1)]
    with pytest.raises(ValueError, match="overlaps"):
        k.require_disjoint((*generation.regions, *writes))
    generation.begin(worker, 1, writes)
    generation.complete(worker, revision=1)
    _reject_before_k(worker, old)
    with pytest.raises(ValueError, match="generation"):
        producer.resident_outputs(run)
    with pytest.raises(ValueError, match="generation"):
        producer.output_bindings()
    _, current = _issued(producer)
    validate_latent_k64(worker, current, 120, DEVICES)


def test_remap_preserves_each_real_endpoint_and_its_completion():
    worker = Boundary()
    producer = _producer(worker)
    run, original = _issued(producer)
    source = producer.resident_outputs(run, latent_owners=LABELS)["latent_k64"]
    validate_latent_k64(worker, source, 120, DEVICES)
    for i, owner in enumerate(LABELS):
        assert source["endpoints"][owner] is original["endpoints"][i]
    _reject_before_k(worker, dict(source, owners=tuple(reversed(LABELS))))
    _reject_before_k(worker, dict(source, publication=None))
    _reject_before_k(worker, dict(source, publication=producer.resident_outputs(run)["c2_state"]["publication"]))
    with pytest.raises(ValueError, match="ordered"):
        producer.resident_outputs(run, latent_owners=set(LABELS))
    _reject_before_k(worker, dict(source, completion=Mock(spec=RunHandle, finalized=True)))
    endpoints = dict(source["endpoints"])
    endpoints[1], endpoints[0] = endpoints[0], endpoints[1]
    addresses = {owner: ep.address for owner, ep in endpoints.items()}
    _reject_before_k(worker, dict(source, endpoints=endpoints, addresses=addresses))


def test_no_lazy_publication_after_a_write_before_first_observation():
    worker = Boundary()
    producer = _producer(worker)
    run = producer.launch(worker.entry)
    producer.wait(run)
    assert producer._output_run is not None
    image = producer._output_run[1]["state"]
    with pytest.raises(ValueError, match="overlaps"):
        k.require_disjoint((*image.regions, k.region("changed state", producer.fields[7, "state"].address, 1)))
    image.begin(worker, 1, [k.region("changed state", producer.fields[7, "state"].address, 1)])
    image.complete(worker, revision=1)
    with pytest.raises(ValueError, match="generation"):
        producer.resident_outputs(run)


def _reader(worker, generation):
    with ExitStack() as pending:
        generation.require(worker, 1)
        generation.retain(worker, pending)
        with _binding(worker) as batch:
            batch.callback(pending.pop_all().close)
    plan = k.Binding(
        worker=worker,
        arguments=TaskArgs(),
        fields={},
        frames=(),
        pipeline=True,
        members=tuple(range(8)),
        cores=tuple(range(8)),
        owner=0,
        device_ids=DEVICES,
        batch=batch,
        delivery=None,
        writeback=None,
        input_dependencies=(),
        producer=None,
        rows=4,
        quant_mode=2,
        observe_input=False,
        traffic={},
        image=None,
        generation=None,
        writes=(),
        cache=None,
        start=0,
        targets=(),
        prefix=(),
        latent_image=generation,
    )

    plan.root = plan.arguments
    plan.root_signature = k.argument_signature(plan.root)
    return plan, k.Registration(plan, worker.entry)


@pytest.mark.parametrize("fail", [False, True])
def test_in_flight_writer_and_consumer_protect_only_live_prefixes(fail):
    worker = Boundary()
    producer = _producer(worker)
    run = producer.launch(worker.entry)
    base = producer.fields[0, "latent"].address.base
    live = [k.Region("first", (base,), 1)]
    assert producer._output_run is not None
    with pytest.raises(ValueError, match="generation"):
        producer._output_run[1]["latent"].check(worker, 0, live)
    run.wait()
    source = producer.resident_outputs(run)["latent_k64"]
    generation = validate_latent_k64(worker, source, 120, DEVICES)
    plan, entry = _reader(worker, generation)
    consumer = plan.launch(entry)
    assert generation.readers == 1
    with pytest.raises(ValueError, match="reader"):
        producer.launch(worker.entry)
    assert worker.submits == 2
    with pytest.raises(ValueError, match="reader"):
        generation.begin(worker, 1, live)
    k.require_disjoint((*generation.regions, k.Region("tail", (base + 512,), 1)))
    if fail:
        consumer._error = RuntimeError("consumer failure")
        with pytest.raises(RuntimeError, match="consumer failure"):
            plan.finish(consumer)
    else:
        plan.finish(consumer)
    # A failed L2 Run keeps the borrowed storage until teardown.
    assert generation.readers == 1
    if fail:
        with pytest.raises(RuntimeError, match="teardown"):
            plan.batch.close()
        assert generation.readers == 1
        return
    plan.batch.close()
    assert generation.readers == 0
    delayed = source["publication"]
    with pytest.raises(ValueError, match="generation"):
        producer.launch(worker.entry)
    _, current = _issued(_producer(worker))
    with pytest.raises(ValueError, match="generation"):
        delayed.require(worker, "latent", source)
    validate_latent_k64(worker, current, 120, DEVICES)
    with pytest.raises(ValueError, match="generation"):
        plan.launch(entry)
    assert worker.submits == 3


@pytest.mark.parametrize("confirmed", [False, True])
def test_failed_production_never_issues_a_result(confirmed):
    worker = Boundary()
    producer = _producer(worker)
    run = producer.launch(worker.entry)
    error = ValueError("injected producer failure")
    run._error = error if confirmed else RunReclamationUnconfirmed(error)
    with pytest.raises(type(run._error)) as failure:
        run.wait()
    assert failure.value is run._error
    with pytest.raises(type(run._error)):
        producer.resident_outputs(run)
    assert producer.batch._state == "quarantined"


def test_interrupted_producer_wait_preserves_pending_ranges():
    worker = Boundary()
    producer = _producer(worker)
    run = producer.launch(worker.entry)
    run.interrupted = True
    with pytest.raises(TimeoutError):
        producer.resident_outputs(run)
    assert not run.finalized
    assert producer._output_run is not None
    with pytest.raises(ValueError, match="generation"):
        producer._output_run[1]["latent"].check(worker, 0, producer.writes)
    source = producer.resident_outputs(run)["latent_k64"]
    validate_latent_k64(worker, source, 120, DEVICES)
    assert run.finalized and worker.submits == 1


def test_confirmed_submission_failure_invalidates_old_run_and_releases_updates():
    worker = Boundary()
    producer = _producer(worker)
    first, old = _issued(producer)
    worker.rejection = RunPreparationRefused("rejected after write admission")
    with pytest.raises(RuntimeError) as outcome:
        producer.launch(worker.entry)
    assert outcome.value is worker.rejection
    _reject_before_k(worker, old)
    with pytest.raises(ValueError, match="completion"):
        producer.resident_outputs(first)
    assert producer.batch._state == "closed" and not producer._active
    worker.rejection = None
    with pytest.raises(ValueError, match="generation"):
        producer.launch(worker.entry)
    _, current = _issued(_producer(worker))
    validate_latent_k64(worker, current, 120, DEVICES)


def test_c2_static_image_excludes_writers_until_retirement():
    worker = Boundary()
    producer = _producer(worker)
    with pytest.raises(RuntimeError, match="busy"), _binding(worker):
        pytest.fail("competing plan acquired the prepared Worker")
    for offset in (0, 127):
        with pytest.raises(ValueError, match="overlaps"):
            k.require_disjoint((*producer.image.regions, k.Region("weight", (512 + offset,), 1)))
    run = producer.launch(worker.entry)
    producer.wait(run)
    producer.output_bindings()
    producer.resident_outputs(run)
    assert run.wait.call_count == 1
    producer.batch.close()
    assert producer.image.closed
    with pytest.raises(ValueError, match="generation"):
        producer.validate()


def test_replacement_requires_binding_wait_after_raw_wait():
    worker = Boundary()
    first = _producer(worker)
    run = first.launch(worker.entry)
    run.wait()
    with pytest.raises(RuntimeError, match="busy"):
        _producer(worker)
    first.wait(run)
    replacement = _producer(worker)
    assert first.image.closed
    with pytest.raises(ValueError, match="generation"):
        first.resident_outputs(run)
    _, issued = _issued(replacement)
    validate_latent_k64(worker, issued, 120, DEVICES)
    replacement.batch.close()


@pytest.mark.parametrize("on_submit", [True, False])
def test_c2_preserves_original_error_on_unconfirmed_reclamation(on_submit):
    worker = Boundary()
    producer = _producer(worker)
    failure = RuntimeError("failed graph")
    if on_submit:
        worker.rejection = failure
        with pytest.raises(RuntimeError, match="failed graph") as observed:
            producer.launch(worker.entry)
    else:
        run = producer.launch(worker.entry)
        run._error = failure
        with pytest.raises(RuntimeError, match="failed graph") as observed:
            producer.wait(run)
    assert observed.value is failure
    assert producer.batch._state == "quarantined"
    assert not producer.image.closed
    assert all(image.pending for image, _ in producer._active)
    with pytest.raises(RuntimeError, match="teardown"), _binding(worker):
        pytest.fail("unconfirmed Worker admitted another binding")


@pytest.mark.parametrize("replace", [False, True])
def test_batch_wait_retires_unobserved_outputs(replace):
    worker = Boundary()
    producer = _producer(worker)
    run = producer.launch(worker.entry)
    producer.batch.wait(run)
    assert producer._output_run is not None
    outputs = producer._output_run[1]
    if replace:
        with _binding(worker) as replacement:
            pass
        replacement.close()
    else:
        producer.batch.close()
    for image in outputs.values():
        assert image.closed
        for field in image.regions:
            k.check_retained_write(worker, field.starts[0], field.size)
    with pytest.raises(ValueError, match="generation|completion"):
        producer.resident_outputs(run)
    _, current = _issued(_producer(worker))
    validate_latent_k64(worker, current, 120, DEVICES)
