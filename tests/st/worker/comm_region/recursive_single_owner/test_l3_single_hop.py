#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Private L3→L2 single-hop delegated-region scene test."""

from __future__ import annotations

import pytest
from simpler.worker import Worker

from tests.st.worker.comm_region._mpi_prerequisites import require_direct_mpi

from ._helpers import (
    _RUNTIME,
    SUCCESS_PLATFORMS,
    _assert_clean_session,
    _assert_delegated_live_region,
    _handshake,
    _install_release_probe,
    _stream_config,
    build_chip_callable,
    close_owned_workers,
    create_live_region,
    install_lifecycle_recorder,
    make_l3_submit,
    run_two_lifecycles,
)


@pytest.mark.manual(["a5"])
@pytest.mark.platforms(SUCCESS_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.manual(["a2a3"])
@pytest.mark.parametrize("transport", ["mailbox", "mpi"])
def test_l3_single_hop_two_lifecycles(st_platform, st_device_ids, transport):
    if transport == "mpi":
        if st_platform not in ("a2a3", "a2a3sim"):
            pytest.skip("this Direct MPI region case requires A2/A3 TMR")
        require_direct_mpi()
    chip_callable = build_chip_callable(st_platform)
    worker = Worker(
        level=3,
        l2_transport=None if transport == "mpi" else transport,
        device_ids=[int(st_device_ids[0])],
        num_sub_workers=0,
        platform=st_platform,
        runtime=_RUNTIME,
    )
    recorder = None
    primary = None
    try:
        recorder = install_lifecycle_recorder(worker)
        chip_handle = worker.register(chip_callable)
        worker.init()
        run_two_lifecycles(
            worker,
            provider_path="L3/L2[0]",
            submit_chip=make_l3_submit(chip_handle),
            recorder=recorder,
            provider_forked=transport == "mailbox",
        )
    except BaseException as exc:
        primary = exc
        raise
    finally:
        try:
            close_owned_workers(primary, worker)
        finally:
            if recorder is not None and recorder.restore is not None:
                recorder.restore()


@pytest.mark.platforms(["a2a3", "a2a3sim"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.manual(["a2a3"])
def test_mpi_region_reuses_device_after_host_failure(st_platform, st_device_ids):
    require_direct_mpi()
    device = int(st_device_ids[0])
    chip = build_chip_callable(st_platform)
    provider = "L3/L2[0]"
    with Worker(level=3, device_ids=[device], platform=st_platform, runtime=_RUNTIME) as worker:
        worker.register(chip)
        worker.init()
        releases = _install_release_probe(worker)

        def fail_after_region_commit(orch, _args, _config):
            region = create_live_region(orch, provider)
            _assert_delegated_live_region(region, provider.encode("ascii"), 1)
            raise RuntimeError("controlled host failure after Region commit")

        with pytest.raises(RuntimeError, match="controlled host failure after Region commit"):
            worker.run(fail_after_region_commit, config=_stream_config())
        _assert_clean_session(worker, next_transaction_id=2, releases=releases)

    with Worker(level=3, device_ids=[device], platform=st_platform, runtime=_RUNTIME) as worker:
        submit = make_l3_submit(worker.register(chip))
        worker.init()
        releases = _install_release_probe(worker)

        def reuse(orch, _args, config):
            region = create_live_region(orch, provider)
            _assert_delegated_live_region(region, provider.encode("ascii"), 1)
            submit(orch, region, config)
            _handshake(orch, region, 1)

        worker.run(reuse, config=_stream_config())
        _assert_clean_session(worker, next_transaction_id=2, releases=releases)
