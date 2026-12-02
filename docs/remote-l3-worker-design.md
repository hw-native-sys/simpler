# Direct MPI worker design

An L4 orchestration callback can submit to an L3 worker on either host. An L3 callback can submit to an L2 worker on either host. Both use the same public submission API and the same Direct MPI command transport. At L3 the receiver executes an orchestration function and schedules its own children. At L2 the receiver owns a device context and executes the chip callable. A SUB rank executes a Python callable on its parent's host.

## Launch and placement

The supervisor validates the static topology and starts one MPI job. Rank 0 runs the controller. An executor entry binds an MPI rank to a host, parent rank, role and parent-local worker ID. L2 placement also specifies its physical device. The controller uses the topology's worker IDs to choose children. NEXT_LEVEL and SUB each have their own ID space, so worker 0 of each role can coexist under one parent. The transport derives distinct route IDs for them. The topology validator requires SUB placement to share the parent's level and host. Communication-domain ranks identify domain members independently of MPI process rank and worker ID.

The startup gate distributes rank-specific bootstrap records and detects startup failure. Once inside MPI, ranks exchange readiness over the declared parent–child edges. A nested L3 binds routes to its own executors before serving its parent. HELLO reports the negotiated protocol, route identity, feature bits, process ID and chip resource grants. The supervisor collects individual cleanup reports and the MPI job exit status. The gate and report listeners belong to the supervised launch.

See the [supervisor](../python/simpler/mpi_direct_supervisor.py), [topology validator](../python/simpler/mpi_direct_topology.py) and [rank runtime](../python/simpler/mpi_direct_runtime.py).

## Submission and execution

The Orchestrator creates parent-owned task slots and dependency edges. The Scheduler dispatches ready slots to the selected endpoint. The MPI request carries a callable digest, parent dispatch identity, tensor descriptions, scalars and CallConfig. A receiver resolves the digest in its own registry.

| Child role | Execution in the receiving rank | Completion |
| ---------- | ------------------------------- | ---------- |
| NEXT_LEVEL L3 | Resolve the Python dispatcher, rebuild its arguments and invoke the inner Worker. Its callback submits to its own logical children. | Report success after the inner run settles, or return a bounded error. |
| NEXT_LEVEL L2 | Resolve the chip callable, materialize arguments on its device and stage a native run. The chip lane owns its physical resource lease. | Report native progress when negotiated and strong completion after observation and cleanup. |
| SUB | Resolve the Python function and invoke it with mapped arguments in the executor process. | Return the result status on the SUB route. |

Startup descriptors and explicit registration controls install callables. A dispatcher entry and an inner L3 registry entry have different consumers. Python import descriptors, serialized Python callables and chip callable payloads go to the target that can execute them. The public handle is usable after installation succeeds on its selected targets. The process-local executable slot and device pointers stay with those targets.

See [callable registration](callable-identity-registration.md), the [L2/L3 executor](../python/simpler/remote_l3_session.py) and the [SUB executor](../python/simpler/mpi_sub_executor.py).

## Storage and data movement

Placement determines whether a receiver can open a named host backing. On one host, shared-memory descriptors can name ordinary allocations or heap slices. Each rank resolves and bounds-checks its own mapping. A device or domain buffer is owned by the rank with the corresponding device context. Remote references identify that owner and the permitted byte range. Copies, export/import and domain allocation/release use ordered controls. Device-to-device kernel loads and stores use the communication domain and its materialized windows. MPI carries command frames and any explicit copy payloads.

See [buffers and transports](remote-l3-worker-design/buffers-and-transports.md) and [communication domains](comm-domain.md).

## Ordering and failure

A new TASK, TASK_STAGE or CONTROL occupies a fresh command sequence. Activation, cancellation and observation refer to an existing task sequence. L2 progress distinguishes staged preparation, actual launch, physical end and terminal completion. An explicit observe on an incomplete launch enters the native driver on its owner thread while rank control remains able to deliver cancellation and heartbeat. A completion belongs to the dispatch named by its sequence. The Scheduler uses that outcome to release dependent work or propagate failure.

A heartbeat proves that the rank's transport is responding. Hardware recovery, data correctness and final resource release require their own evidence. During shutdown an executor settles owned work and releases its own resources. A missing or failed rank cleanup report makes the supervised run incomplete.

See the [protocol](remote-l3-worker-design/protocol.md), [chip progress loop](../python/simpler/mpi_chip_progress.py) and [cleanup report handling](../python/simpler/mpi_direct_cleanup.py).

## Executable example

The vector-add example builds an L4 tree with two L3 executors and their L2 children. The controller targets logical L3 worker IDs, submits tensors, copies the outputs back, checks each element and releases owner handles. Its host parameters allow the same tree to run on one host or on two hosts with suitable devices. [Example source](../examples/workers/l4/vector_add_mpi_direct_l3/main.py)
