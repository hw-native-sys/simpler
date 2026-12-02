# Single-rank L2 Worker lifecycle

The launcher starts one MPI rank on the selected device. The rank initializes
its L2 Worker, allocates 4 KiB, checks the allocation and frees it. The
supervisor records cleanup when the application exits.

## Run

```bash
python examples/workers/l2/hello_worker/main.py -p a2a3sim -d 0
```

The same application can be launched directly:

```bash
simpler-mpi-direct --local-device 0 --platform a2a3sim --app examples.workers.l2.hello_worker.main:application
```

Within the callback, `Worker.current()` returns the L2 that owns the device.
The vector-add example uses the same single-rank placement to run and verify a
compiled kernel. [Vector add](../vector_add/)
