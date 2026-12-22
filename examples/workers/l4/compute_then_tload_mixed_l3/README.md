# Compute and exchange in one L4 Worker

Each L3 owns one chip. Both chips use the same retained communication
domain for two rounds. Each round has three synchronous Worker runs.

1. Each chip adds its local operands and stores 256 floats in the input
   buffer, 2048 bytes into its window. Element `i` on rank `r` is
   `110 * r + 3 * i` in the first round. The second round adds 1000 to each
   value so that stale reads are visible.
2. After both stores finish, the [peer TLOAD kernel](../global_tload_mixed_l3/README.md)
   reads the same offset on the other rank and adds the two vectors.
3. The application checks the local output and subtracts it from the sum
   to check the other chip's contribution independently on each rank.

The application verifies that the domain reference stays unchanged and
that release reclaims the windows after the second round.

## Run from the application host

Follow the [two-host setup](../../README.md#examples-that-span-two-machines).
Replace the addresses and interpreter path with values for your hosts.
Direct MPI defaults to two A3 machines. For two A5 machines in the same
superpod, add `--platform a5` to the command below.

```bash
python -m examples.workers.l4.compute_then_tload_mixed_l3.main \
    --local-host 192.0.2.10 --remote-host 192.0.2.20 \
    --local-devices 0 --remote-devices 0 \
    --python /opt/simpler/rank-python
```

[run_parent.sh](run_parent.sh) activates the project virtual environment
and accepts the same options. See [main.py](main.py) for the task graph
and [two_host.py](../two_host.py) for the Direct MPI deployment.
