# Peer TLOAD across two L3 schedulers

L4 allocates a [communication domain](../../../../docs/comm-domain.md)
with one member per chip. Each member stores 256 floats. Element `i` on
domain rank `r` starts at `100 * r + i`. A peer TLOAD kernel reads and sums
that element over all members. The application checks the entire output of
each chip before closing the tree.

Each L3 resolves its chip registration through `args.handle(0)`.
The domain reference and target ID keep their own scalar indices.
The first chip under each L3 participates in a group submission. Additional
chips receive individually directed tasks. Use `--local-devices 0
--remote-devices 0` for the two-card variant. The Network1 tests cover
one and two devices per host.

## Run from the application host

Follow the [two-host setup](../../README.md#examples-that-span-two-machines).
Replace the addresses and interpreter path with values for your hosts.
This example uses Direct MPI on two A3 machines.

```bash
python -m examples.workers.l4.global_tload_mixed_l3.main \
    --local-host 192.0.2.10 --remote-host 192.0.2.20 \
    --local-devices 0,1 --remote-devices 0,1 \
    --python /opt/simpler/rank-python
```

[run_parent.sh](run_parent.sh) activates the project virtual environment
and accepts the same options. See [main.py](main.py) for the task graph
and [two_host.py](../two_host.py) for the Worker declarations.
