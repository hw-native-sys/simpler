# A5 HBG two-card EP2 decode step

Build and run the DSpark K5 workload from a Simpler checkout with the A5 HBG
runtime and the standard test dependencies. The case needs no PyPTO installation,
PyPTO-lib checkout, PTOAS executable, external weights or captured binaries.

Each rank runs one HBG graph with
online PGO disabled. Each request starts at position 131072 (128K history).
The step runs three draft layers and a Markov proposal, then 40 target layers,
sampling, acceptance and a draft KV cache update.

| Parameter | Target | Draft |
| --------- | -----: | ----: |
| Requests per rank | 1 | 1 |
| Active rows | 6 | 5 |
| MoE capacity in rows | 16 | 16 |
| Routed experts per rank | 12 | 4 |
| Top-K per row | 6 | 3 |
| Weight banks | 1 | 1 |

## Data and communication

Only Dispatch and Combine exchange data or signals during model execution.
With DP2, EP2 and TP1, each rank runs embedding, attention, shared experts,
HC, the LM head and sampling locally. Both Engram layers read a full local
copy of the test table. The TP1 sampling windows remain in the signature
and receive no peer accesses. Window setup and readback run outside the model.

The gate computes weights. Expert selection follows the Full Model's fixed
balanced routing. On each source rank, flatten token and Top-K slot into a
zero-based route index `r`. For `u = r + rank * (active_rows * top_k + 1)`,
the destination rank is `u % 2` and its expert is `(u // 2) % experts_per_rank`.

1. Dispatch sends 5120 bytes of FP8 activations, 160 bytes of E8M0 scales
   and a 32-byte descriptor per route. Each source writes at least one
   descriptor per destination expert. The first carries the row count.
   The receiver waits for notification and repacks the source partitions
   locally. Shared experts can run independently of the peer.
2. Each destination runs MXFP4 W1/W3, weighted SwiGLU and W2 locally.
   Combine returns 5120 BF16 elements per route. The source sums the
   route slots and passes the result and shared expert output to HC Post.

Each stage publishes a 32-bit SET notification after all its sends finish.
The receiver uses `defer_wait` for the local signal to reach the layer index
plus one. The draft and target use separate signals with one slot per source.
Combine depends on local Dispatch receipt, and the next layer's Dispatch
depends on Combine completion. These dependencies protect window reuse.

The fixture uses synthetic history, shared weight banks and a zero vocabulary
projection. Embeddings and routed W2 have opposite signs across ranks.
Constant W1/W3 values let the CPU compute an independent reference for each
return vector. This workload validates communication and scheduling. It
cannot establish checkpoint accuracy or production performance.

## Build and run

Run from the Simpler root after building Simpler for A5. The native compiler
uses the CANN toolchain and Simpler's pinned PTO ISA. Prepare the inputs with
CPU PyTorch before acquiring devices. The tested versions were CANN 9.3.0
and CPU PyTorch 2.7.1.

- `kernel_config.json` maps all 332 entry IDs to C++ sources and LLVM IR
  vector helpers. The EP2-specific sources live in `kernels/vendor/`.
  Entries with the same implementation share source files while retaining
  distinct task names and IDs.
- `dispatch.json` defines the per-rank slices, scalars and communication
  windows. `fixture.json` defines shapes, data types and initializers.
  `inputs.py` generates the nonuniform tensors, including both RoPE profiles.
- The sibling [Full Model](../deepseek_v41_full_model/README.md) supplies
  the native compiler, shared kernels and fixture checks. The EP2 workload
  does not need a prepared Full Model or its compilation cache.

Both devices must support direct peer memory access to each other. The L3
Worker uses the two devices in allocation order as rank 0 and rank 1.
The graph and L2 runs initialize their windows independently. Report generation runs
after device release and uses CPU PyTorch and NumPy. Install Graphviz
(`dot`) to also render the interactive HTML dependency graph.

```bash
case_dir=tests/st/a5/host_build_graph/ds4_1_ep2_2card
out="$PWD/build/ep2-$(date +%Y%m%d-%H%M%S)"
export PYTHONPATH="$PWD:$PWD/python:$PYTHONPATH"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python "$case_dir/prepare.py" --output "$out/program"
export case_dir out mode
task-submit --help
task-submit --skill
for mode in graph l2; do
    mkdir -p "$out/logs/$mode"
    task-submit --device auto --device-num 2 --env case_dir --env out --env mode --env PYTHONPATH \
        --env ASCEND_PROCESS_LOG_PATH="$out/logs/$mode" --run \
        '.claude/skills/onboard-arch-precheck/check.sh a5 && python "$case_dir/run.py" "$mode" "$out/program" "$out/$mode" >"$out/logs/$mode/run.log" 2>&1'
done
python "$case_dir/report.py" "$out/program" "$out/graph" "$out/report" --l2 "$out/l2"
```

For dependencies and traffic only, stop after the graph capture and run
`python "$case_dir/report.py" "$out/program" "$out/graph" "$out/report"`.

Use the same prepared directory for both captures. Each preparation assigns
a fresh `program_id`. The report checks that ID and the capture modes before
writing any files. The two runs can use different device pairs. Use a new
report directory for each invocation, including retries.

Run the CPU checks without allocating devices with
`python -m pytest tests/ut/py/a5/test_ds4_1_ep2.py`.

### Source provenance

The source snapshot derives from PyPTO-lib `953a3d6fb` and PyPTO `91a15d499`
with PTOAS 0.79. These versions identify the export only. The snapshot
uses split MoE kernels, a replicated Engram table, explicit deferred wait
launches and ND scalar loads for B1. The C++ files omit unused functions
for the other core type in mixed kernels. The checked-in LLVM IR is ready
for BiSheng. All build outputs, including `callable.bin`, are local.

## Results and simulation inputs

Both ranks should accept six rows and advance to position 131078. Runtime
checks cover tokens, state, RoPE and finite values. Offline checks read the
final draft and target layer windows on both ranks. They verify per-expert
row counts, slots, activation sources, routing weights, every returned vector
and the final signal for each stage. Intermediate layers reuse the same
windows, so their individual values are unavailable.

For L2, the report requires a complete capture with no dropped records.
It checks the number of AIC and AIV executions for each task and block
against the graph. A 1C2V block requires one AIC and two AIV records.

| Report file | Contents |
| ----------- | -------- |
| `ep2-L2.json` | Perfetto trace with both Worker Views and scheduling events. Alignment preserves each rank's durations. |
| `ep2-workers.json` | Compact Worker Views with all core execution intervals, block indices and task names. |
| `rank0/L2.json`, `rank1/L2.json` | Local task IDs. Direct predecessors distinguish stages sharing compiled notify and wait kernels. |
| `ep2-deps.html` | Optional expandable two-rank MoE graphs from Gate to HC Post. Dashed edges show inferred cross-rank constraints. |
| `ep2-deps.json` | Full model nodes, local edges and cross-rank notification links for simulation. |
| `rank0/deps.txt`, `rank1/deps.txt` | Simpler function IDs, tasks, predecessors and successors. |
| `traffic.csv` | Rows, payload, descriptors and signals per layer, plus totals by model, stage and direction. |
| `summary.json` | Validation results and capture coverage for both ranks. |

### Dependency and traffic accounting

In `ep2-deps.json`, the pair `(rank, task)` identifies a task. `tasks[rank]`
includes kernel tasks, dependency-only nodes and allocations recovered from
edges. `local_edges` deduplicates predecessor and successor pairs. The raw
`deps.json` in the capture directory retains tensor details. Tasks ending
in `_local_skip` are no-op waits for the local source and send no message.

For each `notify_to_wait_completion` link, `send` and `notify` belong to
`src`, while `wait` and `consumer` belong to `dst`. A simulator can register
the wait early. Complete it only after the peer data and notification arrive.
There is no global barrier per message.

Count `payload_bytes + metadata_bytes + signal_bytes` per link. Fixed routing
yields 172 one-way notifications per step, with 7,888,664 bytes for Dispatch
and 15,206,744 bytes for Combine, including signals. These counts follow
the route and buffer layouts and exclude link headers, retries and local polling.

### Two-card timeline

The device clocks have separate origins. The merged trace assumes equal
clock rates during one step and derives an offset from observed events
without adding synchronization. In either direction, the notification block
for the remote rank must start before that rank starts the corresponding
`dispatch_gather` or `combine_reduce`. Wait registration can occur earlier.

Let `delta` be the offset added to rank 1 timestamps. Each notification from
rank 0 gives a lower bound, `delta >= notify_start_0 - consumer_start_1`.
The reverse direction gives an upper bound,
`delta <= consumer_start_0 - notify_start_1`. The report rejects an empty
intersection and otherwise uses its midpoint. The `alignment` field in
`summary.json` records the interval and its half-width. This estimate cannot
resolve the latency of an individual transfer.
