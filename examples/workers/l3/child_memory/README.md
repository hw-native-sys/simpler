# child_memory — load weight once, run kernel many times

The application uploads a weight once to child 0. Each of two Program runs
submits two tasks using that device weight and the same Host input buffer.
The application fills the buffer with 7 for the first run and 9 for the
second, after the first run completes. Each task receives the current value.

| Step | Application call | Lifetime |
| ---- | ---------------- | -------- |
| Select and allocate | `memory = worker.device_memory(worker_id=0)`, then `weight = memory.malloc(nbytes)` | The caller owns the device allocation. |
| Upload | `worker.copy_to(weight, host_buffer)` | The bytes remain available across both runs. |
| Submit | `weight.tensor(shapes, dtype)` in two calls to `orch.submit_next_level(..., worker=0)` | Each Tensor view refers to the same buffer. |
| Release | `memory.free(weight)` after the last `worker.run(...)` returns | All consumers have completed. |

## Run

```bash
python examples/workers/l3/child_memory/main.py -p a2a3sim -d 0   # simulator
python examples/workers/l3/child_memory/main.py -p a2a3   -d 0   # hardware
```

Only `a2a3` / `a2a3sim` are supported — the example reuses the kernel
sources from `examples/a2a3/tensormap_and_ringbuffer/vector_example/kernels`,
which are a2a3-only.

## Verification

Each run checks both results.

1. **Both outputs match a torch golden** — `f = (a + w + 1) * (a + w + 2) + (a + w)`.
2. **Both outputs match byte-for-byte.** Both submissions use the
   same device weight and the current Host input.
