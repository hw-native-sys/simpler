# Worker API Examples

This directory demonstrates how to drive the simpler runtime **directly through the
`Worker` class**, without going through the `@scene_test` framework.

If you want to **write and test kernels** with golden comparison, automatic
case parametrization, and pytest integration, use `@scene_test` instead — see
the examples under `examples/a2a3/` and `examples/a5/`.

If you want to **understand exactly what the framework does for you** — how a
`ChipCallable` is built from source `.cpp` files, how `TaskArgs` map to device
memory, how `Worker(level=N)` composes chips and sub-workers into a DAG — the
examples here show the full lifecycle step by step.

## Audience

These examples are written for users who are seeing the `Worker` API for the
first time. Every non-obvious line has a comment explaining **why**, and each
example's README walks through the code block by block.

If you already know `@scene_test` and just want a quick syntactic map to the
raw API, skim [`l2/hello_worker/main.py`](l2/hello_worker/main.py) first — it
is the smallest possible correct program.

## Layout

```text
workers/
  l2/                       # Single-chip examples (one NPU device)
    hello_worker/           # Worker(level=2).init().close(), no kernels
    worker_malloc/          # malloc/copy_to/copy_from/free round-trip, no run()
    vector_add/             # One AIV kernel, TaskArgs, golden check
  l3/                       # Multi-chip examples (host-level DAG)
    multi_chip_dispatch/    # Worker(level=3) + orchestration + SubWorker
    child_memory/           # one rank-local device allocation reused across tasks
    device_copy_offset/     # copy_to/copy_from with offsets across the fork, no kernels
  l4/                       # Direct MPI on one or two hosts
    vector_add_mixed_l3/        # two-chip group on each host
    global_tload_mixed_l3/      # peer TLOAD over one shared domain
    compute_then_tload_mixed_l3/ # compute and then exchange in the same domain
    vector_add_mpi_direct_l3/   # remote allocations and per-rank cleanup
    direct_mpi_tasks/           # compute and Python SubWorker tasks
```

Why no `tensormap_and_ringbuffer/` layer? Because every example here hard-codes
`runtime="tensormap_and_ringbuffer"` in its `Worker(...)` call — that is the
default user-facing runtime. The other runtime (`host_build_graph`) is
covered by scene tests under `tests/st/`, not here.

## Examples that span two machines

The [L3 Direct MPI example](l3/multi_chip_dispatch/README.md#direct-mpi-across-one-or-more-hosts)
uses one L3 Worker to drive a local L2 and a remote L2 on A2/A3 or A5.

The three `mixed_l3` examples share [two_host.py](l4/two_host.py). The application
constructs `Worker(level=4, deployment=...)`. A single `init()` places
one L3 on each host with one L2 child per listed device.

```text
L4 application @ 192.0.2.10
|-- local  L3 @ 192.0.2.10
|   `-- L2 @ 192.0.2.10 device=0
`-- remote L3 @ 192.0.2.20
    `-- L2 @ 192.0.2.20 device=0
```

Install matching MPICH, mpi4py and Simpler builds on both hosts.
Use reachable IPv4 addresses and make sure MPICH can launch processes
on the peer via SSH. The application and rank processes need the same
Python modules. If the checkouts or virtual environments differ, put
a wrapper at the same absolute path on both hosts and pass that path
as `--python`. Each wrapper activates its local environment, enters
the checkout and executes Python with the supplied arguments.

For example, on the application host run

```bash
python -m examples.workers.l4.global_tload_mixed_l3.main \
    --local-host 192.0.2.10 --remote-host 192.0.2.20 \
    --local-devices 0 --remote-devices 0 --python /opt/simpler/rank-python
```

| Option | Meaning |
| ------ | ------- |
| `--local-host`, `--remote-host` | Application and peer IPv4 addresses. |
| `--local-devices`, `--remote-devices` | Comma-separated physical device IDs on each host. |
| `--platform`, `--runtime` | Root execution settings. Defaults are `a2a3` and `tensormap_and_ringbuffer`. |
| `--python` | Optional absolute interpreter or wrapper path on both hosts. |
| `--startup-timeout`, `--session-timeout` | Startup and session budgets in seconds. The examples default to 180 and 120. |

For CI, mark a test with `@scene_level(SceneTestLevel.NETWORK1)` and
`@pytest.mark.direct_mpi`. Declare the local and remote device counts,
call `require_mpi(native=True, default_mpich=True)` and read the host
addresses and interpreter from `st_network1_peer.host` and `network1_mpi`.
Use `@pytest.mark.precompile(prepare=...)` to build standalone kernels
before either host reserves devices. See the [Network1 test](l4/global_tload_mixed_l3/test_global_tload_mixed_l3.py)
and [CI guide](../../docs/ci.md).

## Prerequisites

Examples assume you have built and installed the package in a venv:

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install --no-build-isolation .
```

`pip install .` pre-builds runtime binaries into `build/lib/`, which every
example loads on `Worker.init()`. See
[`docs/developer-guide.md`](../../docs/developer-guide.md) for the full build
pipeline.

## Running

Each example has a `main.py` with uniform CLI:

```bash
python examples/workers/l2/hello_worker/main.py -p a2a3sim -d 0
python examples/workers/l2/worker_malloc/main.py -p a2a3sim -d 0
python examples/workers/l2/vector_add/main.py -p a2a3sim -d 0
python examples/workers/l3/multi_chip_dispatch/main.py -p a2a3sim -d 0-1
python examples/workers/l3/child_memory/main.py -p a2a3sim -d 0
python examples/workers/l3/device_copy_offset/main.py -p a2a3sim -d 0
```

Flags:

- `-p / --platform`: `a2a3sim` (simulator, no NPU needed), `a2a3` (real
  hardware), `a5sim`, `a5`. Matches the `--platform` flag on scene tests.
- `-d / --device`: device id for L2, or device range for L3 (e.g. `0-1`).

Simulator (`a2a3sim`) works on any Linux host with gcc; hardware platforms
require an Ascend NPU box with `ASCEND_HOME_PATH` set.

For L4 placement and per-host prerequisites, see [Examples that span two machines](#examples-that-span-two-machines).
The [supervisor example](l4/vector_add_mpi_direct_l3/README.md) also checks each rank's cleanup report.

## Related documentation

- [`docs/hierarchical-level-runtime.md`](../../docs/hierarchical-level-runtime.md) — the L0–L6 level model
- [`docs/chip-level-arch.md`](../../docs/chip-level-arch.md) — what L2 sees
- [`docs/task-flow.md`](../../docs/task-flow.md) — end-to-end data flow
- [`python/simpler/worker.py`](../../python/simpler/worker.py) — Worker source (all comments are useful)
