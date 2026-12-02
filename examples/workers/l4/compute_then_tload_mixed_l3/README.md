# compute_then_tload_mixed_l3

Each L3 directs its first L2 to compute into its Global CommDomain window. The L4 controller fences and verifies the intermediate sums before submitting peer TLOAD on the same windows. Each L2 reads both inputs and writes its own sum. L4 verifies the final sums and releases the domain.

One MPI world contains L4 on the controller host, one L3 on each host, and one L2 per assigned device. Worker IDs are local to each parent. Reserve the selected devices on both hosts and use the same revision and MPI implementation on both. The rank-side Python launcher enters its host's checkout and enables the matching CANN environment. See the [launcher setup](../vector_add_mpi_direct_l3/README.md).

```bash
python -m examples.workers.l4.compute_then_tload_mixed_l3.main \
  --local-host 192.0.2.10 --remote-host 192.0.2.20 \
  --local-devices 0 --remote-devices 0 \
  --python /tmp/simpler-mpi-python
```

The network1 scene test uses the device grants from both hosts. A successful job requires the computational golden and the final cleanup record from every MPI rank.
