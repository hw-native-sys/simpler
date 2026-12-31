# WSE kernel thread modes: validation

The [direct launch tests](../../../tests/st/wse/host_build_graph/direct_launch/test_thread_modes.py)
exercise both modes without a model or model-specific kernel registration.

- `test_single_thread_affine` checks `x[i] = 2 * x[i] + bias` on an uneven
  vector split across Blocks. Each Block runs once on its assigned Core
  executor, including repeated placements. No PE participates.
- `test_mixed_calls_and_graph_instances` alternates `[0, 1, 2, 3]`, a
  single-thread call, `[3, 1]` and another single-thread call. For each
  single-Block PE Task it checks ranks in placement order and exactly one
  `WORKER_RETURN` per selected PE before `TASK_DONE`, then `ROW_RETIRED`.
  It also checks rebinding, rejected launches and replay without tracing.
- `test_admission.py` covers missing orchestration entry points,
  invalid placements, premature successors and cancellation. It delays
  each of the four PEs in turn and checks that the last `WORKER_RETURN`
  precedes `TASK_DONE`, which precedes the next dispatch on that Core.
  A different Core can advance meanwhile.
- `write_notify` covers receiver publication, source ticket release, partial
  submission and recovery with a new Worker. Copy kernels consume their
  tickets before returning. Readers of data-driven outputs check the
  destination byte threshold independently.

## Phase barriers and exit tracking

These tests check the [WSEsim completion contract](deployment.md#block-and-task-completion),
not a hardware implementation. A Device could join one exit signal per
selected PE for the same dispatch generation, with the required memory
ordering. An in-kernel barrier cannot replace that join:

- With all four PEs, `SYNC.CORE` can synchronize a phase if all four reach
  the same round. Even the last barrier can precede more stores, an error
  or a delayed return. It does not prove kernel exit.
- With `[3, 1]`, PE 3 has rank 0 and PE 1 rank 1. `SYNC.CORE` requires four
  PEs; PEs 0 and 2 never enter this Block. For a phase, WSEsim provides
  `wse::init_block_group(args).sync()` over the selected ranks. A Device
  would need a subset barrier or equivalent signalling. Only exits from
  PEs 3 and 1 count toward completion, in either order.

The [pinned PTO CPU model](../../../pto_isa.pin) implements `syncCore()` in
`pto/cpu/linx/runtime.hpp`. It returns immediately without a bound
`currentCore`; otherwise it waits for that context's `activeMask`.
The WSE executor binds PE identity, not a PTO Core context. The
[Core4 test wrapper](../../../tests/st/wse/host_build_graph/dsv41/kernels/incore/kernel.h)
binds one explicitly.

## Reproduction

From a checkout with the project installed in its local virtual environment:

```bash
source .venv/bin/activate
python -c 'from simpler_setup.runtime_builder import RuntimeBuilder; RuntimeBuilder("wsesim").get_binaries("host_build_graph", build=True)'
T=tests/st/wse/host_build_graph
python -m pytest --platform wsesim --runtime host_build_graph --manual include --device 0 \
  --max-parallel 1 --timeout 900 "$T/direct_launch/test_thread_modes.py" "$T/test_admission.py" \
  "$T/calendar" "$T/test_chip_swimlane.py" "$T/write_notify" "$T/dma/test_dma_lifetime.py"
```

The `write_notify` copy-gate tests require Linux. The DMA lifetime test
uses a 4096-byte transfer across a page boundary on both Linux and macOS.
The scheduler reports individual device cases separately from the local
pytest summary. See
[execution modes](deployment.md#execution-modes) and [trace output](README.md#pe-swimlane).
