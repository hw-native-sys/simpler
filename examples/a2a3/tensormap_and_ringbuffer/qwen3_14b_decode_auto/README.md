# Qwen3-14B decode with AUTO dependencies

This A2/A3 TMR example runs the same 40-layer decode step as
[the MANUAL example](../qwen3_14b_decode/README.md). It shares the driver,
37 registered kernels, device-resident inputs and torch reference. AUTO
changes the orchestration source and entry symbol. The default case uses batch 16, sequence
length 3500 and seed 1234. The fixture occupies about 38 GiB.

TensorMap derives the dependencies without explicit task IDs. The seed task
writes the four projection accumulators with ordinary INOUT arguments. The
output, gate, up and down projection tasks use
[parallel INOUT groups](../../../../docs/orchestrator.md#parallel-inout-writes-in-auto-scope)
for their atomic adds. Each group is local to the overlapping storage.
The residual casts and SiLU tasks use the same API for disjoint column bands
addressed from the original buffer base. Readers use the ordinary descriptors
and wait for every overlapping producer. No private split-K partial buffers
or extra reduction kernels are required.

Four ordinary INOUT dummy tasks per layer join the writers of the output
projection, normalized MLP input, gate/up accumulators and SiLU output.
Each join runs without a compute kernel. For example, all 17 SiLU tasks
read the same pair of gate/up buffers. Each waits on a single shared join
instead of independently collecting the same writers.

For each of the five K splits, AUTO submits one 17-block SPMD task for gate
and one for up. The block index selects a 1024-column band. MANUAL submits
six bands together and the remaining eleven individually. Both compute
170 gate/up blocks per layer. AUTO issues 10 gate/up tasks per layer and
leaves the two single-band kernels (IDs 31 and 32) unused. Account for this
difference when comparing orchestration time with MANUAL.

## Run

From the repository root, prepare the A2/A3 runtime and compile the example
before allocating a device.

```bash
case_dir=examples/a2a3/tensormap_and_ringbuffer/qwen3_14b_decode_auto
python "$case_dir/test_qwen3_14b_decode_auto.py" -p a2a3 --compile-only
```

On an allocated A2/A3 device, run the default correctness check for the
output and both KV caches. The driver also accepts the MANUAL example's
`--rounds`, `--skip-golden` and `--enable-dep-gen` options.

```bash
python "$case_dir/test_qwen3_14b_decode_auto.py" -p a2a3 -d "$TASK_DEVICE"
```
