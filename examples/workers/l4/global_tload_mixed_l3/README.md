# global_tload_mixed_l3

Each L2 exports one fabric window into the Global CommDomain. An AIV kernel reads every member’s input with peer TLOAD and writes the sum to its own result window. The controller verifies every result after directed submissions. It changes all inputs and poisons all outputs before running and verifying grouped submissions.

One MPI world contains L4 on the controller host, one L3 on each host, and one L2 per assigned device. Worker IDs are local to each parent. Reserve the selected devices on both hosts and use the same revision and MPI implementation on both. The rank-side Python launcher enters its host's checkout and enables the matching CANN environment. See the [launcher setup](../vector_add_mpi_direct_l3/README.md).

```bash
python -m examples.workers.l4.global_tload_mixed_l3.main \
  --local-host 192.0.2.10 --remote-host 192.0.2.20 \
  --local-devices 0 --remote-devices 0 \
  --python /tmp/simpler-mpi-python
```

The network1 scene test uses the device grants from both hosts. A successful job requires the computational golden and the final cleanup record from every MPI rank.
