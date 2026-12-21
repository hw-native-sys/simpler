# Runtime Variants (a2a3)

Two runtime implementations live under `src/a2a3/runtime/`, each providing a different graph-building strategy. The `RUNTIME_CONFIG.runtime` field in `kernel_config.py` selects which runtime to use.

## Comparison

| Feature | host_build_graph | tensormap_and_ringbuffer |
| ------- | ---------------- | ------------------------ |
| Graph built on | Host CPU | AICPU (device) |
| Task storage | Fixed `Task[]` array | Ring buffer (`TaskDescriptor[]`) |
| Dependencies | Explicit edges | Auto-derived via TensorMap |
| Memory management | Host-side | Ring buffer heap (GM) |
| Concurrent build+schedule | No | Yes (always) |
| Profiling support | Basic | Multi-level hierarchy |
| Batch/streaming | No | Yes (flow control, back-pressure) |
| Active AICPU roles | 1 completion resolver and up to 3 schedulers, plus 1 materializer for recorded Graphs | 1 orchestrator and up to 3 schedulers |
| Use case | Development, debugging | Production workloads |

## host_build_graph

The simplest runtime. The host CPU builds the complete task dependency graph before launching device execution. Orchestration runs on the host side.

- Task storage: fixed array (up to 131,072 tasks)
- Scheduling: AICPU receives the pre-built graph and dispatches by traversing dependencies
- No device-side orchestration overhead

See [host_build_graph/docs/RUNTIME_LOGIC.md](../runtime/host_build_graph/docs/RUNTIME_LOGIC.md) for details.

## tensormap_and_ringbuffer

The primary production runtime. Uses ring buffers for task slots and output memory, with a TensorMap for automatic dependency tracking.

- Task storage: `TaskDescriptor[]` in shared memory ring buffer
- Memory: GM Heap ring for output buffer allocation
- Dependencies: automatically derived from tensor read/write patterns via TensorMap
- The runtime selects `min(4, usable)` active AICPU threads and requires at least two usable CPUs.
- Multi-ring: HeapRing, TaskRing, and DepPool split into 4 independent instances for nested scope isolation
- Supports streaming, flow control, large batch sizes, and multi-level profiling

See [tensormap_and_ringbuffer/docs/](../runtime/tensormap_and_ringbuffer/docs/):

- [RUNTIME_LOGIC.md](../runtime/tensormap_and_ringbuffer/docs/RUNTIME_LOGIC.md) — Full system design
- [MULTI_RING.md](../runtime/tensormap_and_ringbuffer/docs/MULTI_RING.md) — Multi-ring buffer architecture
- [SUBMIT_BY_CLUSTER.md](../runtime/tensormap_and_ringbuffer/docs/SUBMIT_BY_CLUSTER.md) — Cluster submission design
- [profiling_levels.md](../runtime/tensormap_and_ringbuffer/docs/profiling_levels.md) — Profiling levels
- [device_log_profiling.md](../runtime/tensormap_and_ringbuffer/docs/device_log_profiling.md) — Device log profiling guide
- [pmu-profiling.md](../../../docs/dfx/pmu-profiling.md) — PMU design and per-task CSV output
- [chip-swimlane-profiling.md](../../../docs/dfx/chip-swimlane-profiling.md) — chip swimlane and scheduler-phase profiling
- [args-dump.md](../../../docs/dfx/args-dump.md) — Per-task argument capture

## Shared Components

Ring buffer and submit type definitions are duplicated per-runtime (not in a shared `common/` directory):

- `{runtime}/runtime/ring_buffer.cpp` — Ring buffer data structures (HeapRing, TaskRing, DepListPool)
- `{runtime}/runtime/runtime_types.h` — Task descriptor types, resource shapes

Cross-architecture shared files are in `src/common/task_interface/`:

- `data_type.h` — DataType enum and element size helpers
- `tensor.h` — unified strided `ChipTensor` type + `TensorArgType` (host↔device data transport)
- `task_args.h` — TaskArgs template (separated tensor/scalar argument storage)
