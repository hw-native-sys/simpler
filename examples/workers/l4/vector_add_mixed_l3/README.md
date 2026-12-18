# Two-chip vector groups on two hosts

Each L3 sends one vector group to its two L2 children. The application
uses Host Buffers for the first L3 and `remote_malloc`, `remote_copy_to`
and `RemoteTensorRef` for the peer. A single L4 run submits both groups.
The application reads back the remote outputs with `remote_copy_from` and
checks both results on each host against `(a + b + 1) * (a + b + 2) + a + b`.

The L4 registers the chip program once per L3 using `subtree=` and registers
one orchestration function for both L3 nodes. Each group carries its own
L3 registration through `args.add_handle(chip)`. On L3, `args.handle(0)`
returns that scheduler's chip handle.

## Run from the application host

Follow the [two-host setup](../../README.md#examples-that-span-two-machines).
Replace the addresses and interpreter path with values for your hosts.
This example uses Direct MPI on two A3 machines.

```bash
python -m examples.workers.l4.vector_add_mixed_l3.main \
    --local-host 192.0.2.10 --remote-host 192.0.2.20 \
    --local-devices 0,1 --remote-devices 0,1 \
    --python /opt/simpler/rank-python
```

[run_parent.sh](run_parent.sh) activates the project virtual environment
and accepts the same options. See [main.py](main.py) for the task graph
and [two_host.py](../two_host.py) for the Worker declarations.
