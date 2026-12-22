# Qwen AUTO accumulator ownership and dense overlap checks

Measured on 2026-12-22. Both alternatives were dropped.

## Question

Can the seed task allocate its own accumulators to save a dependency per
split? Would a fast path for identical contiguous views save more time in
the remaining TensorMap lookups?

## Experiment

Use the [A2/A3 TMR AUTO decode example](../../examples/a2a3/tensormap_and_ringbuffer/qwen3_14b_decode_auto/README.md)
on an Ascend910_9392 with batch 16, sequence length 3500, 40 layers and
seed 1234. Keep the four shared joins and the TMR same-group lookup
shortcut. For each gate/up K split, submit six SPMD blocks and eleven
individual tasks, matching the MANUAL partition.

- In the baseline, allocate all four accumulators with `alloc_tensors` and
  pass them to kernel 8 as ordinary INOUT arguments.
- In the second variant, move kernel 8 to the outer layer scope. Pass four
  `TensorCreateInfo` outputs and use the returned tensors in all splits.
  Their creator dependencies now cover initialization.
- In the third variant, also return `COVERED` early for identical, nonempty,
  zero-offset views with canonical strides and a matching storage extent.

The table gives means in milliseconds for the last ten of eleven rounds per
variant on the same device. Output and both full KV caches passed the torch
comparison in every variant.

| Variant | Orch | Effective |
| ------- | ---: | --------: |
| Existing allocation and INOUT seed | 11.578 | 39.016 |
| Seed owns accumulators | 10.828 | 39.274 |
| Seed owns accumulators plus dense shortcut | 10.658 | 39.214 |

## Decision

The ownership change saved 0.750 ms of orchestration but added 0.258 ms to
the step. With twelve SPMD bands and five individual bands the same tradeoff
held (8.650 to 8.339 ms Orch, 38.724 to 38.930 ms Effective). The extra
view checks saved just 0.170 ms of Orch in the six-band experiment. Keep
the simpler ownership and overlap rules. Revisit these options for an
orchestration-bound workload with many more initialization dependencies
or repeated identical views.
