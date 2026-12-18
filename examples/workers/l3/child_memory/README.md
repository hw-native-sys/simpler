# child_memory — load weight once, run kernel many times

Child 0 owns a weight buffer that two kernel submissions read. The Host uploads the
weights once and checks both results.

| Step | Application call | Lifetime |
| ---- | ---------------- | -------- |
| Select and allocate | `memory = worker.device_memory(worker_id=0)`, then `weight = memory.malloc(nbytes)` | The caller owns the device allocation. |
| Upload | `worker.copy_to(weight, host_buffer)` | The bytes remain available across both submissions. |
| Submit | `weight.tensor(shapes, dtype)` in two calls to `orch.submit_next_level(..., worker=0)` | Each Tensor view refers to the same buffer. |
| Release | `memory.free(weight)` after `worker.run(...)` returns | Both consumers have completed. |

## Run

```bash
python examples/workers/l3/child_memory/main.py -p a2a3sim -d 0   # simulator
python examples/workers/l3/child_memory/main.py -p a2a3   -d 0   # hardware
```

Only `a2a3` / `a2a3sim` are supported — the example reuses the kernel
sources from `examples/a2a3/tensormap_and_ringbuffer/vector_example/kernels`,
which are a2a3-only.

## Verification

The example asserts two things:

1. **Both outputs match a torch golden** — `f = (a + w + 1) * (a + w + 2) + (a + w)`.
2. **Both outputs match byte-for-byte.** The second submission reads the same
   device weight after the first submission completes.
