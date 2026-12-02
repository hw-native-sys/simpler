# `multi_chip_dispatch/` — two chips, one orchestration, one SubWorker

Dispatches the same `vector_add` `ChipCallable` to two chips (each with its own
input tensors), then fires a Python `SubWorker` callable that depends on both
chip outputs. The smallest correct L3 program.

The application compiles its chip callable before launching MPI. The local
topology places an L3 root and one L2 rank per device. A Python SubWorker
runs on the root host. Inside the application, `Worker.current()` returns
the ready L3 root.

## Layout

```text
multi_chip_dispatch/
  main.py
  kernels/
    aiv/vector_add_kernel.cpp       # same kernel as l2/vector_add (copy)
    orchestration/vector_add_orch.cpp  # same orch as l2/vector_add (copy)
  README.md
```

Both kernel files are verbatim copies from `../../l2/vector_add/kernels/` —
kept in this directory so each example is independently readable. If you've
read through the L2 example the kernel / orchestration sources are already
familiar.

## The DAG

```text
                         ┌────────────────────┐
                         │  vector_add on     │
                         │  chip 0            │ ──┐
                         │  (a0, b0) → out0   │   │
                         └────────────────────┘   │
                                                  ▼
                                         ┌───────────────┐
                                         │  SubWorker    │
                                         │  (Python fn)  │
                                         └───────────────┘
                                                  ▲
                         ┌────────────────────┐   │
                         │  vector_add on     │   │
                         │  chip 1            │ ──┘
                         │  (a1, b1) → out1   │
                         └────────────────────┘
```

Three nodes, two edges. The sub waits until **both** chip tasks finish because
its `TaskArgs` includes both `host_out[0]` and `host_out[1]` tagged `INPUT`.
The scheduler infers this from the tags; you never list dependencies
explicitly.

## Callable registration and shared buffers

The application registers the chip callable and the Python verification function
on its initialized root. It fills buffers from `worker.create_buffer()` through
their `host_view()`. Each colocated chip rank imports the named POSIX backing
when its task runs. The output tensor retains the same identity and view when
the CPU verification task receives it. The application releases the buffers
after `Worker.run()` completes. The launcher closes the worker tree.

## Run

```bash
python -m examples.workers.l3.multi_chip_dispatch.main -p a2a3sim -d 0-1
```

The SubWorker compares all 16,384 elements of each output with its expected
sum. Successful runs print `both chip outputs passed the host SubWorker golden
check` and a cleanup report for each rank.

### Remote chips with Direct MPI

The MPI topology describes an L3 controller and one L2 rank per allocated
device. An L2 declares `level: 2`, its device in `device_ids`, and the
rank of its owning L3 in `parent_rank`. Devices on the same host still
have independent ranks. The program uses one submit and readback path for
every child Worker ID.

Prepare the callable on the CPU before reserving devices:

```bash
python -m examples.workers.l3.multi_chip_dispatch.mpi_direct \
  --prepare-chip-image vector-add.chip --platform a2a3
```

With the devices reserved on each MPI host and a compatible MPI launcher
and Python on those hosts, execute the prepared callable:

```bash
python -m examples.workers.l3.multi_chip_dispatch.mpi_direct \
  --topology topology.json --chip-image vector-add.chip --tiles 16 --rounds 20
```

Each CHIP submission computes `--tiles` separate 16,384-element vector adds.
Each run checks every output element following the native task fence; the
supervisor also checks cleanup reports. For a standalone L3 the reported
`Worker.run` time includes dispatch and completion and excludes explicit
staging and readback. For an L4 tree the reported L4 round includes each L3's
input staging and golden check. The JSON output records raw nanoseconds and
the number of CHIP calls per run. Compare identical topologies and timing
scopes, vary the number of tiles to study request granularity, and retain
the callable image when comparing versions.

For a nested L4 deployment using communication-domain windows, see
[vector_add_mpi_direct_l3](../../l4/vector_add_mpi_direct_l3/README.md).

## Same-host scheduling measurements

On one reserved A3, the parent submitted one CHIP call at a time. Each tile
ran a 16,384-element float32 vector add. Inputs changed each round, the output
was filled with NaNs, and every element was checked. The main-branch baseline
was `bc7b0be095`. The MPI candidate included the rank-tree changes based on
`835ce8e5d`. Both variants used the same compiled CHIP image.

For a **fixed 64 tiles**, the table gives median cumulative time inside
`L3.run` across ten batches per variant. CPU time is cumulative process time
for the controller and includes its progress threads.

| CHIP submissions × tiles per call | Local mailbox wall (ms) | MPI wall (ms) | Local mailbox CPU (ms) | MPI CPU (ms) |
| --------------------------------- | ----------------------: | ------------: | ---------------------: | -----------: |
| 64 × 1 | 392.95 | 386.91 | 399.11 | 696.59 |
| 4 × 16 | 51.58 | 42.29 | 51.90 | 81.66 |
| 1 × 64 | 13.34 | 13.45 | 13.51 | 25.11 |

Each variant ran twice in mailbox/MPI/MPI/mailbox order on the same card,
with four warm-ups per launch. Timers exclude initial startup, explicit input
staging, readback and golden checks. The mailbox route used mapped host buffers
and the MPI route used leaf allocations with explicit copies. Neither total
application throughput nor cross-host fabric latency can be derived from these
dispatch windows. The shared-machine results are observations for this workload.
