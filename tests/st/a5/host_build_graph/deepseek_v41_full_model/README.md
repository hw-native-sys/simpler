# DeepSeek V4.1 Flash DSpark K5 A5 HBG ST

The fixed K5 workload exercises Calendar with the complete DeepSeek target
model, draft model and token acceptance on two A5 devices in one UB group.
It uses EP2/DP2, LM head TP1, 12 active requests per rank and 8192 tokens of
synthetic history KV per request. Each rank has 12 target experts and four
draft experts.

The test checks every dispatch for 24 full-width requests, agreement between
accepted, draft and bonus IDs, and finite outputs. Both job modes use seeded
BF16 embedding weights and sampling inputs with the same frozen history and
request state. The LM heads keep zero weights, so an independent CPU calculation
can predict the five greedy tokens and the nonzero stochastic bonus that varies
with the seed. Daily compares the token and request-state outputs exactly and
checks the context and query RoPE values with absolute tolerance `1e-6`.

## Source provenance and preparation

`case.json` records the Lib and PyPTO pins for the generated snapshot. The
Lib entry is `models/deepseek_v4_1_flash/decode_fwd_dspark.py` with
`--ep 2 --dp 2 --lm-head-tp 1 --weight-bank-size 1 --active-requests 12
--start-pos 8192 --experts-per-rank 12 --draft-experts-per-rank 4
--balanced-routing`.

`kernels/orchestration/` contains `l2_decode_fwd_dspark.cpp`. `kernels/aic/`
and `kernels/aiv/` hold the generated kernels, and `kernels/vpto/` holds
their VF LLVM IR helpers. The external Lib sources and fused expert entries
live in `kernels/vendor/`. At the case root, `kernel_config.json` records
signatures and includes, and `dispatch.json` describes rank arguments and
communication windows. `fixture.json` and `fixture_data/` describe the input
tensors and carry their compressed data.
The fixture retains the synthetic history of the two-card run. The two ranks
share compressed RoPE data and reconstructed tensors are checked against
their SHA-256 digests.

The VPTO helpers are lowered when exporting the Lib snapshot. Export the
register helpers as LLVM IR with PTOAS 0.79 using `--pto-arch=a5
--pto-backend=vpto --vmi-fastmath=false --emit-vpto-llvm-ir` and the
`--enable-vecscope-mem-bar` value from each helper's
`pypto.reg_auto_sync` setting. Apply PyPTO's `prepare_llvm_for_bisheng`
compatibility pass to the exported IR and end each file with one newline.

Build the current checkout for A5 and activate its environment. The ST uses
CANN 9.3.0 and the checkout's pinned PTO ISA to compile the C++ and LLVM IR.
Run the following before acquiring devices.

```bash
case_dir=tests/st/a5/host_build_graph/deepseek_v41_full_model
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python "$case_dir/main.py" prepare
python "$case_dir/main.py" verify
```

`verify` reloads the native callable from the checkout cache in a fresh
process and writes `st-ready.json` under `build/dsv41-hbg` or
`DSV41_READY_DIR`. The replay checks the receipt and reads the callable
with cache-only mode.

To prepare the same workload for optimized AICPU, build
`host_build_graph_aicpu` for A5 and append `--runtime host_build_graph_aicpu`
to both preparation commands. The AICPU test uses its own default readiness
receipt. If setting `DSV41_READY_DIR` explicitly, use a separate directory for
each runtime.

## Pytest and timing analysis

Use TaskQueue to reserve cards from one A5 UB group and run the A5
architecture precheck inside the allocation. The L3 `SceneTestCase` selects
two cards from the supplied pool and registers the cached callable before
initializing its Worker. Both CI jobs reserve the two devices declared by the
case. Per-PR adds `--skip-golden` for a smoke run. Daily runs the command below
to check the output reference additionally.

```bash
python -m pytest "$case_dir" --platform a5 --runtime host_build_graph \
    --manual only --device "${TASK_DEVICE:?}" --max-parallel 1 -p no:xdist -sv
```

For the optimized AICPU arm, pass `--runtime host_build_graph_aicpu` to
pytest. For an A/B timing run, add `--rounds N`. The replay stages the resident
tensors once and restores the mutable host inputs before each dispatch.
The common ST diagnostic policy disables capture for multi-round timing.
Use the same physical cards, snapshot and toolchain for both builds. Run the
report command below after releasing the cards. It writes `k5/timing.json`
with per-rank HostWall, DeviceWall and AICoreWall samples in microseconds,
plus the median over the slowest rank of each round. The raw samples allow
both sides of an A/B comparison to apply the same warmup exclusion.

For Core Swimlane hardware capture, add `--enable-core-swimlane` and
`--core-swimlane-ring-size-mib 64` to the pytest command. The size is MiB per
physical core per slot. The report records the capture path, status and largest
per-core payload for each rank. [Convert the raw capture offline](../../../../../docs/dfx/README.md#core-swimlane-on-a5-hardware)
to open it in Perfetto.

For a graph or chip timing capture, add `--enable-dep-gen`, `--enable-chip-swimlane 2`, or both
to the pytest command. With both flags, the replay restores the same
initial state for separate graph and swimlane passes. After releasing the
cards, run the report command with the report directory shown by pytest,
or the value set in `DSV41_REPORT_DIR`.

```bash
python "$case_dir/main.py" report --report-dir "$DSV41_REPORT_DIR"
```

The report writes `deps_viewer.txt` for a dependency capture and a
Perfetto `swimlane.json` for a chip timing capture. When both are present,
it writes `merged_swimlane.json` with dependency arrows and records the
device span in the capture's `trace.json`. Per-rank exports are under
`k5/trace-*/rank*/`. Use a fresh report directory for each run to retain the
artifacts from both A/B arms. CI uploads the functional receipt, runtime
logs and JUnit.
