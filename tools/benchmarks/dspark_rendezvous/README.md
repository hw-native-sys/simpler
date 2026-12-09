# DSpark prelaunch rendezvous on Ascend 950PR

This benchmark compares Calendar and optimized AICPU on the two-card
DeepSeek V4.1 Flash DSpark K5 fixture. The rendezvous waits until both
rank workers have prepared their native runs, then releases both for
device submission. The wait remains part of host end-to-end time.

The benchmark relinks a separate copy of each HBG host library, replacing
only the object containing `simpler_launch_run`. At that entry point the
prepared run holds its arguments and resources, and device submission
has yet to begin. The pytest plugin installs a callback in each forked
rank process. The callbacks use a shared two-party barrier with a
45-second timeout. The original host libraries serve the stock arms,
and all arms use the same device binaries.

## Prepare and run

Build and prepare DSpark in a checkout with a project-local `.venv`,
CANN 9.3.0-beta.1, and the pinned PTO ISA. Follow the [DSpark case setup][case]
to build A5 HBG and prepare and verify the cached callable. Use CMake's
`Unix Makefiles` generator for the runtime build so the host link command
is available. Run the commands from the checkout containing this tool.

### Calendar on upstream main

Build the standalone Calendar host probe from the native CMake objects.
The output goes under the benchmark checkout's `build/dspark-rendezvous/`.

```bash
tools_dir="$PWD/tools/benchmarks/dspark_rendezvous"
checkout="$PWD"
.venv/bin/python "$tools_dir/build_host_probe.py" --checkout "$checkout"
```

On the 950PR server, follow the [onboard rules][onboard] and use two
physical cards in one UB group. Keep those cards fixed for the comparison
and use a fresh output directory for each arm. The queue environment
must have the same CANN toolchain available.

```bash
cards=6,7
launcher="$tools_dir/capture.sh"
task-submit --device "$cards" --max-time 600 --run \
    "bash '$launcher' '$checkout' calendar stock outputs/dspark-calendar-stock"
task-submit --device "$cards" --max-time 600 --run \
    "bash '$launcher' '$checkout' calendar rendezvous outputs/dspark-calendar-rendezvous"
```

### Reproduce the four-arm Checkpoint A comparison

Use a separate worktree at the [Checkpoint A commit][checkpoint] from
the `feature/a5-hbg-optimized-aicpu` branch. Prepare the same DSpark case
for both `host_build_graph` and `host_build_graph_aicpu` in that worktree.
Run both Calendar arms above with `checkout` pointing to Checkpoint A
so the runtimes use the same fixture and base revision.

```bash
checkout=/path/to/prepared-checkpoint-a
"$checkout/.venv/bin/python" "$tools_dir/build_host_probe.py" --checkout "$checkout" \
    --runtime host_build_graph --runtime host_build_graph_aicpu
task-submit --device "$cards" --max-time 600 --run \
    "bash '$launcher' '$checkout' aicpu stock outputs/dspark-aicpu-stock"
task-submit --device "$cards" --max-time 600 --run \
    "bash '$launcher' '$checkout' aicpu rendezvous outputs/dspark-aicpu-rendezvous"
```

The optimized AICPU runtime is available in the Checkpoint A worktree
and is outside the scope of this tool.

Each launch performs full output checks in all 25 rounds and reports the
last 20. The report verifies both rank binds finished before either rank
launched for every synchronized round. It writes per-round timings and
summary statistics to `rendezvous-summary.json`. Bind and device times
take the larger rank sample in each round. Host end-to-end measures
the parent `Worker.run`, including validation and copy-back performed
by the runtime. The fixture reset and outer golden comparison occur
outside that measurement.

## Checkpoint A results

The experiment used physical cards 6 and 7, commit `9f5e4f277` and the
same DSpark fixture in all four launches. All 100 full output checks
passed.

| Scheduler | Rendezvous | Median launch skew | Median bind | Device median ± stdev | Host end-to-end median ± stdev |
| --- | --- | ---: | ---: | ---: | ---: |
| Calendar | Off | 8.327 ms | 169.52 ms | 33.73 ± 5.06 ms | 208.95 ± 11.51 ms |
| Calendar | On | 0.039 ms | 227.11 ms | 25.47 ± 0.07 ms | 302.42 ± 11.63 ms |
| Optimized AICPU | Off | 7.433 ms | 365.34 ms | 44.62 ± 5.56 ms | 457.37 ± 40.54 ms |
| Optimized AICPU | On | 0.034 ms | 158.92 ms | 37.14 ± 0.11 ms | 210.88 ± 5.76 ms |

Bind costs varied between launches. The measurements establish the
reduction in device timing variability, with one launch per configuration
and insufficient evidence to estimate an end-to-end speedup.

[case]: ../../../tests/st/a5/host_build_graph/deepseek_v41_full_model/README.md
[onboard]: ../../../.claude/rules/running-onboard.md
[checkpoint]: https://github.com/huawei-csl/simpler/tree/9f5e4f277c9bef0cbee5f0cd3b2d98797fbbc09b
