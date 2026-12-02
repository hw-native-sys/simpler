# global_tload_mpirun_l3

The network1 test assigns two devices on each host to the shared peer TLOAD workload. Four device windows participate. Both directed and grouped submissions must produce a fresh sum for every member.

One MPI world contains L4 on the controller host, one L3 on each host, and one L2 per assigned device. Worker IDs are local to each parent. Reserve the selected devices on both hosts and use the same revision and MPI implementation on both. The rank-side Python launcher enters its host's checkout and enables the matching CANN environment. See the [launcher setup](../vector_add_mpi_direct_l3/README.md).

```bash
python -m examples.workers.l4.global_tload_mpirun_l3.main \
  --local-host 192.0.2.10 --remote-host 192.0.2.20 \
  --local-devices 0,1 --remote-devices 0,1 \
  --python /tmp/simpler-mpi-python
```

The network1 scene test uses the device grants from both hosts. A successful job requires the computational golden and the final cleanup record from every MPI rank.
