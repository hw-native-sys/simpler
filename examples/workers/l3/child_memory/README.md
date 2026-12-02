# Persistent weights on an MPI chip worker

The L3 application creates host input and output buffers and registers one chip callable.
Inside its orchestration function, `worker.alloc_child_tensor(0, ...)` allocates a weight buffer
on the L2 device. `orch.copy_to()` uploads the weights. Two chip tasks reuse that allocation.
The MPI protocol identifies the allocation by its session handle and generation. The L2
process resolves it to device memory on each submission.

Run on the simulator with:

```bash
python -m examples.workers.l3.child_memory.main -p a2a3sim -d 0
```

The application checks both outputs against the golden result and against one another.
The L2 worker releases its device allocation when the session closes.
