# Per-AIV SDMA queue wrap and retained-run reuse

The A5 HBG test runs real peer TGETs on two and four ranks with diagnostics disabled and enabled.
Each physical AIV owns one SDMA queue in the Worker workspace.

A sync-start producer spans `rt_available_aiv_count()` AIV blocks.
Each execution stays below the default capacity of 64 conditions.

1. Each AIV submits 33 transfers in each of two runs, crossing the queue's 64 payload slots.
2. The third run reuses the retained communication domain and submits one more transfer per AIV.
3. Consumers depend on the entire producer task, inspect its public completion records, and add 7 to all transferred values.

The test groups the records from `send_request_entry` by their completion-counter address and checks the following.

- One physical AIV and one logical block per queue in each run, covering every AIV in the launch.
- Consecutive post IDs in submission order and the same completion address per physical AIV across runs.
  A logical block can run on a different AIV in a later launch.
- Stable communication contexts across all three runs.
- Distinct epoch/rank/transfer data, complete transferred and consumed values, and exactly one submission/consumption per item.
- Unchanged inputs, unused regions, payload guards and metadata guards.

The first transfer is 4 MiB; the others contain eight floats in guarded views. The 128-lane bound only reserves fixture storage; the actual topology comes from the run. All numerical assertions remain active when diagnostics are disabled.

The 67 submissions establish cumulative slot wrap and retained-workspace continuity.
Separate SDMA completion cases verify a real PENDING window and independent business progress.
The [paired AIV test](../sdma_shared_channel/test_sdma_shared_channel.py) checks that a local prefetch and subsequent peer GETs use the same queue on one AIV while the other AIV has its own queue.

Hardware only: the current PTO-ISA SDMA implementation has no CPU simulation backend. Pass the repository's A5 architecture precheck, then run this directory's pytest inside a `task-submit --device auto --device-num 4` allocation using `$TASK_DEVICE`. Preserve the CANN library environment. Each `queue-reuse.json` retains per-rank, per-queue and per-epoch post-ID evidence.
