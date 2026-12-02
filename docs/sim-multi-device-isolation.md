# Sim Multi-Device Isolation

## Problem

When 2+ ChipWorkers run concurrently on the sim platform, `host_runtime.so` global state causes crashes. Root causes identified:

1. **Task cookie core-ID collision**: `platform_set/get_cpu_sim_task_cookie()` keys by `(core_id, reg_task_id)`. Both instances allocate cores 0-8, so one instance consumes the other's cookies.
2. **Affinity gate counter collision**: `platform_aicpu_affinity_gate()` uses process-global atomic counters shared across all instances.
3. **`clear_cpu_sim_shared_storage()`** destroys the process-global `pthread_key`, breaking other running instances.

## Rank isolation

Each simulated chip has its own L2 MPI rank. Each rank loads its own instance of
`host_runtime.so`, so task cookies, affinity counters and thread-local storage
remain private to that process. The L3 scheduler can drive both chips concurrently.

```text
L3 scheduler
  ├── Direct MPI → L2 rank 1 → ChipWorker for simulated device 0
  └── Direct MPI → L2 rank 2 → ChipWorker for simulated device 1
```

The receiving rank decodes the task frame and materializes its chip arguments
before invoking the simulator. Same-host buffers use an explicit shared backing
when multiple ranks need to access the same bytes.

## Why Not Fix the Globals

The global state in `host_runtime.so` spans multiple files (`cpu_sim_context.cpp`, `platform_aicpu_affinity.cpp`, `chip_swimlane_collector_aicpu.cpp`, `device_log.cpp`) and is deeply embedded in the AICPU/AICore thread model. Fixing each one individually is fragile. Process isolation solves all of them at once with zero platform code changes.

## Implementation

The [Worker manager](worker-manager.md) schedules dispatch. The [MPI
runtime](../python/simpler/mpi_direct_runtime.py) starts rank services and
drives the transport. The [executor command loop](../python/simpler/remote_l3_session.py)
resolves requests in the receiving process.
