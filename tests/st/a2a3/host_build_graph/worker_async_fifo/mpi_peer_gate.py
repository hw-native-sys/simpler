# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Observe native launches and service the peer-read kernel's two control words on each L2."""

import ctypes
from pathlib import Path

from simpler.worker import Worker


def install(root):
    directory = Path(root)
    submit = Worker._submit_cancellable_l2
    wait = Worker._wait_run_handle
    gates = {}

    def bind_gate(worker, target, args, config, **kwargs):
        # An MPI controller cannot supply an L2-local GM pointer. Resolve only
        # the test gate here, leaving the actual domain context untouched.
        marker = args.scalar(1)
        if not marker:
            return submit(worker, target, args, config, **kwargs)
        # A scalar sent in logical worker order must reach the matching domain
        # member even when the second group reverses its worker list.
        (state,) = worker._global_node_domains.values()
        context = state.contexts[0]
        slot, rank = divmod(marker - 1, 2)
        assert rank == context.domain_rank
        assert args.scalar(0) == context.device_ctx
        assert args.tensor(2).buffer.identity == context.buffers[f"gate{slot}"].identity
        with worker._child_prov_lock:
            address = worker._child_alloc.get(args.tensor(2).buffer.identity).base
        local = args._with_scalar_values([args.scalar(0), address])
        run, cancel = submit(worker, target, local, config, **kwargs)
        gates[marker] = (run._run_id, address)
        return run, cancel

    def observe(worker, run_id, timeout):
        # The Direct MPI command loop polls the front Run while staging and
        # activating its successor. Never hold a reply or alter the wait result.
        for marker, (identity, address) in tuple(gates.items()):
            native = worker._chip_run_for(identity)
            if native is None or not native.launched:
                continue
            # Same control-only copies as DeviceGate. A controller-side copy
            # would wait for the running task before it could release the gate.
            state = ctypes.c_int64()
            worker._chip_worker.copy_from(ctypes.addressof(state), address, 8)
            if state.value == -1:
                (directory / f"expired-{marker}").touch()
                del gates[marker]
                continue
            if state.value == 1:
                entered = directory / f"entered-{marker}"
                if not entered.exists():
                    entered.touch()
                if (directory / f"release-{(marker - 1) // 2}").exists():
                    worker._chip_worker.copy_to(address + 128, ctypes.addressof(state), 8)
                    del gates[marker]
            # Publish the launch after sampling entry. The controller may
            # release its predecessor as soon as this acknowledgement appears.
            launched = directory / f"launched-{marker}"
            if not launched.exists():
                launched.touch()
        return wait(worker, run_id, timeout)

    Worker._submit_cancellable_l2 = bind_gate
    Worker._wait_run_handle = observe
