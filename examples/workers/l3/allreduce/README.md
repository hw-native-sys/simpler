# Allreduce — minimal L3 Worker demo

Simplest "how to use the L3 `Worker` interface for a collective" demo.
Walks through the full flow:

1. **`WorkerSpec(3, children=...)`** — create a host-level worker on the target platform
2. **`worker.register(chip_callable)`** — register a compiled `ChipCallable`
   (onephase allreduce kernel + orchestration shim)
3. **`worker.init()`** — start the selected chip workers; lazy base-communication init
4. **`orch.allocate_domain(...)`** — allocate a communication domain with a
   `CommBufferSpec` scratch window
5. **`orch.submit_next_level_group(chip_handle, args_list, cfg, workers=...)`** —
   submit every mutually waiting allreduce rank as one group
6. **`entry = worker.register(orch_fn, kind="orch")`** — keep the orchestration in the parent
7. **`worker.run(entry, ...)`** — execute the DAG and golden-check against
   the known expected sum

For the full algorithm corpus (twophase, ring, bidirectional_ring, ibing),
see the scene tests at
[`tests/st/worker/collectives/allreduce/`](../../../../tests/st/worker/collectives/allreduce/).

## Run

```bash
# Simulation (2 ranks)
python examples/workers/l3/allreduce/main.py -p a2a3sim -d 0-1

# Hardware (2 ranks)
python examples/workers/l3/allreduce/main.py -p a2a3 -d 0-1
```

## File Structure

```text
allreduce/
├── kernels/
│   ├── aiv/
│   │   └── allreduce_onephase_kernel.cpp
│   └── orchestration/
│       └── allreduce_onephase_orch.cpp
├── main.py
└── README.md
```

On Linux the CLI selects mailbox on A2 and Direct MPI on A3 and A2/A3
simulation. Explicit `--transport mpi` fails on A2.
