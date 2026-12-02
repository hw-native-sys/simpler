# Direct MPI worker protocol

The parent and each child exchange versioned SLR3 frames over MPI. The current wire version is 14. Parent–child command requests, replies, lifecycle and health use distinct MPI tags. Receivers verify the tag, frame type, session and route identity. The supervisor's pre-MPI gate and final-report exchange have a separate launch contract. The field definitions and bounds live in the [Python codec](../../python/simpler/remote_l3_protocol.py), [native codec](../../src/common/hierarchical/remote_wire.cpp) and [MPI runtime](../../python/simpler/mpi_direct_runtime.py).

## Frames

| Frame | Contents and purpose |
| ----- | -------------------- |
| HELLO | Ready state, protocol version, process ID, route/session identity, communication profile, role features, pipeline depth and granted resource sets. |
| TASK, TASK_STAGE | Dispatch identity (parent run, dispatch, slot, group index and size), callable digest, CallConfig and task arguments. TASK starts ordinary dispatch. TASK_STAGE requests preparation on an L2 endpoint with staging support. |
| TASK_ACTIVATE, TASK_CANCEL, TASK_OBSERVE | Refer to the existing task sequence. The executor activates prepared work, requests cancellation, or drives observation. |
| TASK_PROGRESS | Reports the progress kind, preparation disposition, admission capacity and physical chip lease identity. The parent can distinguish validation, native preparation, launch and physical end. |
| COMPLETION | Names the sequence and reports terminal success or bounded error plus measured admission capacity where applicable. |
| CONTROL, CONTROL_REPLY | Typed and versioned command, sequence-matched status and result. Covers callable registration, allocations, copies, imports, domains, mappings and owner-side device controls. |
| HEALTH, SHUTDOWN | Rank liveness and ordered termination. Final cleanup is accounted for per rank by the supervisor. |

## Task arguments

A task can contain named host tensors, remote tensor descriptors, scalars and per-scalar references resolved by the destination. CallConfig includes its runtime-environment overrides. The inner L3 reconstructs orchestration arguments. The L2 owner resolves native addresses and context tokens before constructing chip arguments. SUB opens supported host backings and calls the registered Python function. Task tags and explicit dependency edges have already been consumed by the parent's Orchestrator.

## Ordering and bounds

New TASK, TASK_STAGE and CONTROL sequences increase on a route. Follow-up signals name live tasks, and replies correlate by sequence. Registration and resource controls validate the target role, owner, generation and bounds required by the operation. Protocol and payload versions are checked before materialization. The codec limits frame and field sizes, including strings, tensor counts and error text. During an explicit chip observation the rank bounds its deferred command bytes, preserves FIFO order and delivers cancellation of live sequences. A rejected route or expired observation cancels the active work and fails the route.

The [native endpoint](../../src/common/hierarchical/remote_endpoint.cpp), [executor loop](../../python/simpler/remote_l3_session.py) and [protocol tests](../../tests/ut/py/test_remote_l3_protocol.py) specify the role-specific behavior.
