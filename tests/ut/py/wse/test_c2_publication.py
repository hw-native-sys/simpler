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
from threading import Condition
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

from tests.st.wse.host_build_graph.dsv41.common import compressor_binding
from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as storage
from tests.st.wse.host_build_graph.dsv41.common.indexer_runtime import Registration
from tests.st.wse.host_build_graph.dsv41.common.peer_binding import Uploads
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.c2_compressor import program as c2
from tests.st.wse.host_build_graph.dsv41.operators.k import program as k
from tests.st.wse.host_build_graph.dsv41.operators.k.kernels.orchestration.latent_binding import validate_latent_k64

DEVICES = (3,)
LABELS = (1, 0, 34, 3, 4, 5, 6, 7)


@pytest.fixture(autouse=True)
def _cpu_submission(monkeypatch):
    def launch(binding, entry, config, before_submit, *, kernel):
        return binding.batch.launch(entry, binding.arguments, config, before_submit=before_submit)

    monkeypatch.setattr(compressor_binding, "launch_direct", launch)


class Boundary:
    def __init__(self):
        self.level = 2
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
        self._operation_lease = Mock(side_effect=lambda _: nullcontext())
        self._callable_transaction_lock = Mock(side_effect=lambda _: nullcontext())
        self._resolve_handle = Mock(return_value=SimpleNamespace(target=None))
        self._validate_map_aliases = Mock()
        self._names_device_allocation = Mock(return_value=False)
        self.copy_to = Mock(side_effect=AssertionError("invalid K64 input reached H2D"))

    def submit(self, handle, args, config):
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
            fields[rank, field] = Endpoint(address, width, child, 36 * (rank % 4) + rank // 4, DEVICES[0])
        writes.append(storage.region("latent", fields[rank, "latent"].address, 512))
        writes.append(storage.Region("kg", (fields[rank, "state"].address.base - 512,), 2048))
    root = TaskArgs()
    for index in range(compressor_binding.ROOT_SCALARS):
        root.add_scalar(int(index == 2))
    with _binding(worker) as batch:
        producer = c2.Deployment(
            batch=batch,
            device_ids=DEVICES,
            placement=(),
            ranks=(),
            roles=(),
            frames=(),
            fields=fields,
            options=dict(owners=tuple(range(8)), main=False),
            arguments=root,
            writer_masks=(),
            indirect=(),
            source_bindings=(),
            cache=None,
            pool_updates=(),
            writes=tuple(writes),
            metadata=dict(permit=None, generation=None, revision=0),
        )

        producer.image = storage.Image(worker, (storage.Region("C2 weight", (512,), 128),), batch=batch)
        storage.activate_batch(batch, (producer.image,))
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
    storage.begin_writes(worker, [storage.Region("tail", (base + 512,), 1)])
    validate_latent_k64(worker, old, 120, DEVICES)
    writes = [storage.Region("changed byte", (base + offset,), 1)]
    storage.begin_writes(worker, writes)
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
    storage.begin_writes(worker, [storage.region("changed state", producer.fields[7, "state"].address, 1)])
    with pytest.raises(ValueError, match="generation"):
        producer.resident_outputs(run)


def _reader(worker, generation):
    with _binding(worker) as batch:
        generation.require(worker, 1)
        generation.retain(worker, batch)
        generation.retire_with(batch)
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

    plan.root = SimpleNamespace(
        batch=batch,
        tasks=(plan.arguments,),
        children=(0,),
        images=(),
        reader_cleanup=ExitStack(),
        validate=Mock(),
        abi=Mock(),
    )
    return plan, Registration(plan, object(), worker.entry)


@pytest.mark.parametrize("fail", [False, True])
def test_in_flight_writer_and_consumer_protect_only_live_prefixes(fail):
    worker = Boundary()
    producer = _producer(worker)
    run = producer.launch(worker.entry)
    base = producer.fields[0, "latent"].address.base
    live = [storage.Region("first", (base,), 1)]
    with pytest.raises(ValueError, match="in-flight"):
        storage.preflight(worker, live)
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
        storage.begin_writes(worker, live)
    storage.preflight(worker, [storage.Region("tail", (base + 512,), 1)])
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
    delayed = Uploads(worker, (), DEVICES)
    delayed.protect(generation)
    with pytest.raises(ValueError, match="generation"):
        producer.launch(worker.entry)
    _, current = _issued(_producer(worker))
    with pytest.raises(ValueError, match="generation"):
        delayed.initialize()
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
    assert storage.quarantined(worker)


def test_interrupted_producer_wait_preserves_pending_ranges():
    worker = Boundary()
    producer = _producer(worker)
    run = producer.launch(worker.entry)
    run.interrupted = True
    with pytest.raises(TimeoutError):
        producer.resident_outputs(run)
    assert not run.finalized
    with pytest.raises(ValueError, match="in-flight"):
        storage.preflight(worker, producer.writes)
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
    storage.preflight(worker, producer.writes)
    assert not storage.quarantined(worker)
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
        with pytest.raises(ValueError, match="reader"):
            storage.begin_writes(worker, [storage.Region("weight", (512 + offset,), 1)])
    run = producer.launch(worker.entry)
    producer.wait(run)
    producer.output_bindings()
    producer.resident_outputs(run)
    assert run.wait.call_count == 1
    producer.batch.close()
    storage.begin_writes(worker, [storage.Region("weight", (512,), 128)])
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
    storage.preflight(worker, first.writes)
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
    assert storage.quarantined(worker)
    assert producer.image.readers == 1
    with pytest.raises(RuntimeError, match="teardown"):
        storage.preflight(worker, producer.writes)
    with pytest.raises(RuntimeError, match="teardown"), _binding(worker):
        pytest.fail("unconfirmed Worker admitted another binding")
