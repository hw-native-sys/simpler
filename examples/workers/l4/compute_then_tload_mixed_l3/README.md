# Compute and exchange in one L4 Worker

Each L3 owns one chip. The first run computes a local vector sum and stores
it in a retained communication domain. When that run completes, the second
run checks the per-chip result and invokes the
[peer TLOAD kernel](../global_tload_mixed_l3/README.md). A final run reads
the combined result on both chips and releases the domain. The application
checks both the intermediate and the combined values.

## Run from the application host

Follow the [two-host setup](../../README.md#examples-that-span-two-machines).
Replace the addresses and interpreter path with values for your hosts.
This example uses Direct MPI on two A3 machines.

```bash
python -m examples.workers.l4.compute_then_tload_mixed_l3.main \
    --local-host 192.0.2.10 --remote-host 192.0.2.20 \
    --local-devices 0 --remote-devices 0 \
    --python /opt/simpler/rank-python
```

[run_parent.sh](run_parent.sh) activates the project virtual environment
and accepts the same options. See [main.py](main.py) for the task graph
and [two_host.py](../two_host.py) for the Direct MPI deployment.
