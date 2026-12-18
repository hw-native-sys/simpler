# L2 worker ring sizing

Each worker runs vector addition twice with different inputs. The example
checks both results against PyTorch. It compiles the callable once and creates
a fresh worker for each capacity.

```python
env = RuntimeEnv(ring_task_window=128, ring_heap=8 * 1024 * 1024, ring_dep_pool=256)
worker.init(runtime_env=env)
worker.run(chip_handle, args, CallConfig())
```

A scalar broadcasts to all four TMR rings. A list such as
`ring_task_window=[128, 64, 32, 16]` sizes each scope depth independently.
The heap is in bytes per ring. Omitted fields and zero entries select runtime
defaults. The worker snapshots capacity during initialization.

Run the simulator example from the repository root.

```bash
python examples/workers/l2/worker_runtime_env/main.py -p a2a3sim -d 0
```

Use `-p a2a3` on hardware.
