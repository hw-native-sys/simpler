# vector_add_mixed_l3

Each L3 submits two leaf-owned buffer sets as a group. Each L2 runs the three-kernel vector graph. After the task fence its L3 checks all 16,384 outputs against `(a+b+1)*(a+b+2)+(a+b)` for that device.

One MPI world contains L4 on the controller host, one L3 on each host, and one L2 per assigned device. Worker IDs are local to each parent. Reserve the selected devices on both hosts and use the same revision and MPI implementation on both. The rank-side Python launcher enters its host's checkout and enables the matching CANN environment. See the [launcher setup](../vector_add_mpi_direct_l3/README.md).

```bash
python -m examples.workers.l4.vector_add_mixed_l3.main \
  --local-host 192.0.2.10 --remote-host 192.0.2.20 \
  --local-devices 0,1 --remote-devices 0,1 \
  --python /tmp/simpler-mpi-python
```

The network1 scene test uses the device grants from both hosts. A successful job requires the computational golden and the final cleanup record from every MPI rank.
