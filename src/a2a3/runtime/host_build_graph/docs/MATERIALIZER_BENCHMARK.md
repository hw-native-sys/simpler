# A2/A3 Graph materializer performance

Measured on 2026-11-30 for PR #3308. The same 40-layer Qwen Graph workload
and the repository benchmark corpora run before and after the dedicated
materializer change. Model and kernel sources are identical between the arms.

## Configuration and method

- Baseline: `e02b28c98` (main); candidate: the runtime implementation in PR #3308,
  measured from rebased source snapshot `e686727c2`. The report and benchmark-entry
  repair in the published PR do not change that runtime implementation.
- Atlas A3, device 2, one `task-submit` allocation for the complete comparison:
  `task_20261130_002522_15781814999`. Other users may run on other devices.
- CANN 1028, PyTorch `2.10.0+cpu`, isolated CPython 3.10 environments and
  independently rebuilt A2/A3 native runtime/binding artifacts.
- Both arms use PTO-ISA `45435c0624c1d0d056bf38aa60d4f56dc0ef3b6b`,
  `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, and the same benchmark script.
- Qwen: B16, sequence length 3500, 40 layers, seed 1234. Default thread
  selection gives baseline 3S+1P and candidate 3S+1P+1M.
- Each full benchmark case uses 100 requested rounds. The script's Host mean
  can include a preliminary Host-only round; Device capture counts are retained
  in the original logs. Tables below use the script's untrimmed `Avg` fields.
- Additional Qwen cohorts run A→B→B→A, 50 rounds each. Discard the first five
  chronological rounds of each cohort; aggregate the remaining 90 rounds per arm.
- Clean latency runs disable swimlane collection. Separate one-round level-4
  captures explain scheduling behavior; their instrumentation cost is not used
  as a clean latency measurement.
- `--skip-golden` is the benchmark's standard mode: these runs check execution
  success, not fresh numerical accuracy. The preceding PR CI supplies correctness
  qualification; this report makes no serving-token or end-to-end TPOT claim.

## Qwen Graph repeated measurement

| Metric | Baseline (ms) | Materializer (ms) | Change |
| ------ | ------------: | ----------------: | -----: |
| Host | 37.7668 | 36.3294 | -3.81% |
| Device | 36.9073 | 35.4138 | -4.05% |

| Order | Arm | Retained rounds | Host mean (ms) | Device mean (ms) |
| ----- | --- | --------------: | -------------: | ---------------: |
| 1 | baseline | 45 | 37.7136 | 36.8452 |
| 2 | candidate | 45 | 36.2522 | 35.5022 |
| 3 | candidate | 45 | 36.4065 | 35.3254 |
| 4 | baseline | 45 | 37.8199 | 36.9695 |

## Repository benchmark comparison

All times below are microseconds. Each arrow is baseline → materializer.
A negative change means lower latency. HBG reports Host and full Device wall;
TMR's headline is its Effective orchestrator/scheduler union, with all five
captured columns shown separately.

### HBG

| Workload / case | Host | Device | Device change |
| --------------- | ---: | -----: | ------------: |
| `alternating_matmul_add` / Case1 | 22198.7 → 21733.1 | 804.4 → 804.5 | +0.01% |
| `benchmark_bgemm` / Case0 | 11545.6 → 10998.9 | 674.4 → 677.3 | +0.43% |
| `paged_attention_unroll` / Case1 | 26966.9 → 26041.3 | 1220.1 → 1224.7 | +0.38% |
| `paged_attention_unroll` / Case2 | 8261.1 → 8196.3 | 637.6 → 641.3 | +0.58% |
| `paged_attention_unroll_manual_scope` / Case1 | 26497.8 → 26330.5 | 1222.5 → 1227.5 | +0.41% |
| `paged_attention_unroll_manual_scope` / Case2 | 8171.9 → 8012.6 | 598.8 → 603.1 | +0.72% |
| `batch_paged_attention` / Case1 | 32981.9 → 32391.7 | 2724.5 → 2759.4 | +1.28% |
| `qwen3_14b_decode` / GraphExecutionBatch16Seq3500 | 37366.4 → 36052.6 | 36775.3 → 35487.2 | -3.50% |

### TMR

| Workload / case | Host | Device | Effective | Orch | Sched | Effective change |
| --------------- | ---: | -----: | --------: | ---: | ----: | ---------------: |
| `alternating_matmul_add` / Case1 | 24147.8 → 29935.5 | 834.8 → 830.9 | 805.6 → 801.3 | 805.1 → 800.8 | 796.8 → 792.0 | -0.53% |
| `benchmark_bgemm` / Case0 | 14092.1 → 15004.4 | 829.8 → 824.4 | 800.9 → 795.8 | 764.3 → 759.5 | 792.0 → 786.6 | -0.64% |
| `paged_attention_unroll` / Case1 | 29757.8 → 29635.3 | 1198.7 → 1198.7 | 1169.4 → 1169.1 | 966.9 → 973.3 | 1160.3 → 1159.9 | -0.03% |
| `paged_attention_unroll` / Case2 | 12781.3 → 12884.6 | 652.8 → 646.4 | 623.9 → 617.4 | 458.7 → 448.6 | 615.1 → 608.2 | -1.04% |
| `paged_attention_unroll_manual_scope` / Case1 | 32836.5 → 30644.5 | 1165.3 → 1158.6 | 1136.3 → 1129.5 | 887.8 → 885.7 | 1126.9 → 1120.1 | -0.60% |
| `paged_attention_unroll_manual_scope` / Case2 | 13853.7 → 10367.4 | 618.1 → 621.9 | 589.5 → 593.5 | 425.9 → 430.3 | 580.3 → 584.1 | +0.68% |
| `batch_paged_attention` / Case1 | 33019.8 → 30936.4 | 3750.2 → 3759.7 | 3719.2 → 3728.9 | 3002.1 → 3012.5 | 3708.5 → 3717.8 | +0.26% |
| `sliding_window_deps` / Dense16 | 26600.4 → 22459.8 | 17094.5 → 17009.0 | 17065.2 → 16979.4 | 1574.7 → 1556.1 | 17056.2 → 16970.5 | -0.50% |
| `qwen3_14b_decode` / StressBatch16Seq3500 | 39766.8 → 38309.1 | 34774.3 → 34731.0 | 34738.2 → 34695.1 | 8685.3 → 8701.8 | 34730.9 → 34687.9 | -0.12% |

### Host variance follow-up

The first TMR sweep increased Host means by 23.97% for alternating matmul/add
and 6.47% for BGEMM, while their device Effective windows changed by less than
1%. A separate same-device A→B→B→A follow-up on device 3, task
`task_20261130_003624_1944534606`, uses 100 rounds per cohort and discards its
first five device-captured rounds. These Host increases do not reproduce in the
follow-up; the results do not establish a stable Host speedup either. Both the
original means and the follow-up are retained.

| Workload | Baseline Host (us) | Materializer Host (us) | Host change | Effective change |
| -------- | -----------------: | ---------------------: | ----------: | ---------------: |
| `alternating_matmul_add` | 26337.4 | 24493.6 | -7.00% | -0.01% |
| `benchmark_bgemm` | 17531.7 | 16676.8 | -4.88% | -0.31% |

Across the full corpora, no HBG Device or TMR Effective increase exceeds 2%.

## Instrumented scheduling evidence

The following one-round captures use the same device. First-core latency is
measured from the earliest recorded scheduler phase to the earliest physical
core task start, using raw device cycles. This excludes earlier initialization
and is a scheduling-start measurement, not total Host-to-device startup.
Preparation overlap is the intersection of the union
of `graph_prepare` intervals and the union of physical AICore task intervals,
divided by preparation's interval union. It is temporal overlap, not a causal
attribution of the total speedup.

| Metric | Baseline | Materializer |
| ------ | -------: | -----------: |
| Active threads | 4 | 5 |
| First-core latency (us) | 17.06 | 11.72 |
| Preparation span (us) | 2862.46 | 6737.48 |
| Preparation/compute overlap (%) | 78.81 | 96.28 |
| Physical core span (us) | 37144.70 | 35598.44 |

Preparation records are on baseline threads `0/1/2` and candidate thread `4`; core owners are `[0, 1, 2]` and `[0, 1, 2]` respectively.

Both captures contain 40 Graph executions and 11,080 materialized tasks, with
zero dropped scheduler records. The single M thread takes a longer preparation
span than the baseline three S threads, while the overlap with physical compute
increases and the clean Qwen latency decreases. The overlap percentage is a
mechanism observation from one instrumented run per arm.

## Reproduction and evidence

Build each checkout in its own project-local venv with CANN loaded:

```bash
eval "$(pypto-setup --export)"
source "$ASCEND_HOME_PATH/set_env.sh"
python -m pip install --no-deps --no-build-isolation -e . \
  --config-settings=build.targets=build_package_a2a3
```

Inside one device allocation, activate the respective environment before each
command and run baseline then candidate for each runtime:

```bash
/path/to/checkout/tools/benchmark_rounds.sh \
  -p a2a3 -d "$TASK_DEVICE" -n 100 -r host_build_graph -v
/path/to/checkout/tools/benchmark_rounds.sh \
  -p a2a3 -d "$TASK_DEVICE" -n 100 -r tensormap_and_ringbuffer -v
python examples/a2a3/host_build_graph/qwen3_14b_decode/test_qwen3_14b_decode.py \
  -p a2a3 -d "$TASK_DEVICE" --rounds 50 --skip-golden
# Separate diagnostic capture:
python examples/a2a3/host_build_graph/qwen3_14b_decode/test_qwen3_14b_decode.py \
  -p a2a3 -d "$TASK_DEVICE" --rounds 1 --skip-golden --enable-chip-swimlane 4
```

The benchmark harness selects `test_<workload>.py` before auxiliary tests.
The original unordered `find` selected `test_softmax_prepare.py` for paged
attention, which does not expose Case1/Case2. A regression reproduces this
selection failure; all 14 harness tests pass with the repair. Both measured
arms use that same repair. The initial incomplete sweep is excluded.

Evidence bundle: `pr3308-performance-20261130/evidence.tar.gz`, with benchmark
logs, per-round Qwen tables, raw level-4 captures, build identity and measurement
commands. Parsed values are in `results.json` and `profile-results.json` beside
the bundle. Queue execution and raw artifacts retain the task ID above.
