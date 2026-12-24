# L3 worker ring sizing

One L3 worker dispatches three vector additions to the same L2 chip child.
Each task has separate input and output tensors. The example verifies all
three results against PyTorch.

```python
env = RuntimeEnv(ring_task_window=[128, 64, 32, 16], ring_heap=8 * 1024 * 1024, ring_dep_pool=256)
worker.init(runtime_env=env)
entry = worker.register(orch_fn, kind="orch")
worker.run(entry, args=None, config=CallConfig())
```

The L2 child receives the four TMR task windows, heap sizes and dependency
pool sizes at startup. Choose sizes that accommodate every task on the
worker. The orchestration forwards the run's `CallConfig` to each
`submit_next_level` so the children inherit the diagnostic settings.

Run the simulator example from the repository root.

```bash
python examples/workers/l3/worker_runtime_env/main.py -p a2a3sim -d 0
```

Use `-p a2a3` on hardware.
