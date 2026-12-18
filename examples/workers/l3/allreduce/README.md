# Allreduce — minimal L3 Worker demo

Simplest "how to use the L3 `Worker` interface for a collective" demo.
Walks through the full flow:

1. **`Worker(node, ...)`** — declare an L3 `WorkerSpec` with one L2 child per rank
2. **`worker.register(chip_callable)`** — register a compiled `ChipCallable`
   (onephase allreduce kernel + orchestration shim)
3. **`worker.init()`** — start chip Workers. The example defaults to the mailbox transport.
4. **`orch.allocate_domain(...)`** — allocate a communication domain with a
   `CommBufferSpec` scratch window
5. **`orch.submit_next_level_group(chip_handle, args_list, cfg, workers=...)`** —
   submit every mutually waiting allreduce rank as one group
6. **`worker.run(orch_fn, ...)`** — execute the DAG and golden-check against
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
