# Two-chip vector groups on two hosts

Each L3 sends one vector group to its two L2 children. The L4 creates
Host Buffers for both groups and submits them in a single run. Direct MPI
shares the buffers with the local L3 by file descriptor and copies inputs
to the peer. Once the run completes, the remote outputs are back in the
L4 buffers. The application checks all four results against
`(a + b + 1) * (a + b + 2) + a + b`.

The L4 registers the chip program on all devices and an orchestration
for both L3 workers with `kind="orch", level=3`. The L4 appends its chip handle with `args.add_handle(chip_handle)`.
Each L3 borrows it with `args.handle(0)` before submitting
the two chip tasks together.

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
and [two_host.py](../two_host.py) for the Direct MPI deployment.
