# Peer TLOAD across two L3 schedulers

L4 allocates a [communication domain](../../../../docs/comm-domain.md)
with one member per chip. Each member stores 256 floats. Element `i` on
domain rank `r` starts at `100 * r + i`. A peer TLOAD kernel reads and sums
that element over all members. The application checks the entire output of
each chip before closing the tree.

L4 passes its chip registration via `args.add_handle(chip)`. Each L3 borrows
the handle for its own subtree with `args.handle(0)`.
The domain reference identifies the shared allocation and the local
L2 worker ID selects the target chip.
The first chip under each L3 participates in a group submission. Additional
chips receive individually directed tasks. The Network1 test uses two devices
per host for TMR to exercise both forms of submission. The A5 HBG case uses
one device per host for the group submission.

## Run from the application host

Follow the [two-host setup](../../README.md#examples-that-span-two-machines).
Replace the addresses and interpreter path with values for your hosts.
Direct MPI defaults to A3. For two A5 machines in the same superpod,
add `--platform a5` to select `a5-fabric-v1` for Device HBM windows.
Use `--runtime host_build_graph` for A5 HBG or omit it for TMR.

```bash
python -m examples.workers.l4.global_tload_mixed_l3.main \
    --local-host 192.0.2.10 --remote-host 192.0.2.20 \
    --local-devices 0,1 --remote-devices 0,1 \
    --python /opt/simpler/rank-python
```

[run_parent.sh](run_parent.sh) activates the project virtual environment
and accepts the same options. See [main.py](main.py) for the task graph
and [two_host.py](../two_host.py) for the Direct MPI deployment.
