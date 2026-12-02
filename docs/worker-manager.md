# Worker Manager and Direct MPI dispatch

A hierarchical Worker owns one native scheduler. Its `WorkerManager` keeps a lane for each child in two pools. NEXT_LEVEL submissions select an exact worker ID. SUB submissions use an available CPU worker. A parent can therefore have both NEXT_LEVEL[0] and SUB[0]. Their MPI routes are distinct.

## From submission to completion

1. The application registers a callable and submits its handle and tensor descriptors. The orchestrator records dependencies and publishes the ready task.
2. The scheduler selects the child's lane. The endpoint submits a request to the parent rank's Direct MPI transport hub. A controller progress thread drives MPI traffic for the parent's routes.
3. An L3 child runs its Python orchestration function. An L2 child binds the callable and task arguments in its own chip runtime. A SUB child runs its registered Python callable on the CPU.
4. The endpoint processes replies using the session, route and sequence identity. Chip preparation, launch acceptance and terminal completion occur at different stages. The scheduler uses the corresponding event to release work and retire its dependencies.

## Placement and memory

The launcher creates the MPI world before application execution. Each parent attaches the immediate children declared in the topology. The same parent/child protocol serves same-host and cross-host placement. A nested L3 receives work from its parent and owns the routes to its children.

Each process has its own address space. Use a named HOST buffer for a colocated consumer, or a remote allocation or an explicitly supported import for another placement. A buffer descriptor retains its backing identity across submissions. The chip driver and communication-domain provider determine which device memory is accessible.

## Termination

Shutdown flows through the rank tree. The launcher collects a cleanup report for each expected rank. Missing acknowledgements and missing final reports remain visible when a process fails. Read the scheduler and endpoint definitions for the dispatch contract. See [Scheduler](scheduler.md), [hierarchical runtime](hierarchical-level-runtime.md) and the [Direct MPI application example](../examples/workers/l4/vector_add_mpi_direct_l3/README.md).
