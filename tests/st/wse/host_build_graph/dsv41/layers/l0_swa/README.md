# Native single-submission L0 SWA

`program.prepare()` binds the original full-size base-L0 inputs without executing
operators. `program.launch()` makes one Host submission, containing one native
Host Build Graph per Device. Wait on the returned run and unregister its handle
after completion. The existing `program.deploy()` supports the separately tested
Engram and optional combined-output paths; those paths do not claim single
submission support.

```python
binding = program.prepare(worker, inputs, build_dir=work / "build", device_ids=device_ids)
run, handle = program.launch(worker, binding, config)
try:
    run.wait(timeout=1200)
finally:
    worker.unregister(handle)
```

## Composition and dependencies

`kernels/orchestration/orchestration.cpp` keeps the explicit source-corresponding
operator chain. `import.h` includes original operator implementations and owns
helper kernel ID remapping. The same
`orchestration.cpp` provides four physical Devices, control Core/PE, fence kernel
ID, counter namespace and argument window layout. `single_submission.py` supplies
the matching Python boundary and registration IDs. The orchestration directory
contains only `import.h`, `orchestration.cpp` and `deploy.py`.

The shared [composition helpers](../../common/orchestration/README.md) collect
real task IDs, merge dependencies once, retain Block arguments/predicates and
serialize tasks that reuse a Core. Each Device invocation owns its scheduling
state. `call()` retains independent branches, `fence()` creates an explicit
cross-Device boundary, and `step()` combines the two at the existing L0 sites.

The layer connects named logical outputs and passes deployment policy. Each
operator's Host prepare owns source slicing, physical Core mapping, private SRAM
requests, input alias checks, communication bindings and output Endpoints. The
shared reservation ledger supplies aligned per-Core space and adopts the native
GM cursor. L0 does not decode MLA owner numbers, enumerate SWA lanes, inspect
operator arena constants or decide whether an HC residual prefix is unused.

Reserved preparation returns a thin common `Prepared(native, outputs)` view.
MLA query/window keys are `(token, head_half, lane)`; rotation and hidden outputs
retain the original logical rank order. SWA exposes sixteen token/head-half
attention roots. WO/HC expose named rank-ordered outputs, Gate exposes its
resident route data/capacity, and FFN consumes those bindings. Original native
objects remain available for verification. Active explicit-offset preparation
continues to return its original native object. Neither interface executes
operators or establishes producer completion merely by returning an address.

The complete boundary exceeds the native root's Tensor argument limit. Common
generates direct C++ Args constructors in `build/single/bindings-<sha256>/`, using
thirty actual Core SRAM windows, one bounded home GM window and one Device-mask
scalar: 32 root arguments. Each constructor checks the actual Tensor windows,
relative offsets, tags, shapes, strides and scalar bits against its original
Host arguments. No per-stage parameter table is uploaded to GM. Generated
headers and audit manifests stay in the build directory. Layout/scalar changes
invalidate compilation alongside source, toolchain and child-binary changes;
changing only weight values does not change the bindings.

SRAM reservations follow actual aligned per-Device/Core occupancy, without
lifetime reuse or fixed stage origins. Resident SWA query/window inputs are
upstream views. HC FFN's same-Core residual alias omits its unused 4096-byte
input prefix per owner; its original workspace and peer offsets remain intact.
MLA's six-MiB native contract, WO input's internal hole and full-frame Gate/FFN
initialization/staging remain reserved. GM follows the original prepares'
`next_global_offset`, without an extra argument-table allocation.

Publication, consumption and reuse boundaries use independent cross-Device
arrive/wait counters, outside the eight Device-local Group IDs. All four Devices
participate in each fence. Control kernels share Core 19 with explicit ordering.
The Q and KV compute branches have no dependency on each other; their deliveries
join before reusing overlapping Core sets. Functional Host elapsed time is not
hardware cycle timing.

## Source placement

Source: `wse-kernel-lib@905c503cf3446ca451de3b11add676dc61c4757e`,
`models/dsv41/operators/mla_prolog/deploy.py`.

- HC/QA `[:80]`: Core 0–19 per Device.
- Q heads `[:64]`: Core 0–15 per Device.
- Chained KV `[80:120]`: Core 20–29 per Device.
- Cache producers `[80:112]`: Core 20–27 per Device.

A child slice retains its parent offset. In particular, the standalone
`window_qkv` KV scope `[:40]` is not the chained KV scope. Host data/weight
bindings, actual launch placement and ordered Group members share this mapping.
Concurrent kernels use disjoint Cores; reuse of a Core requires a dependency.

## Acceptance

Run the original full-size golden twice against the same prepared binding:

```bash
.venv/bin/python -m pytest \
  tests/st/wse/host_build_graph/dsv41/cases/layers/l0_swa/test_single_submission.py \
  --platform wsesim --runtime host_build_graph --device 0-3 \
  --manual include --require-pto-isa --pto-session-timeout 1200
```

The case enables ordinary swimlane/dependency and synchronization records, with
full memory capture disabled. Each run checks the original 110 output metrics,
communication observations, four native dispatches, complete barrier evidence,
actual Core/PE placement, ordering of every pair of tasks sharing a Core, and
absence of a false Q-to-KV dependency. It also checks actual SRAM reservation
intervals, the 80 omitted residual prefixes, direct argument fingerprints and
cache stability across both runs. The existing
30-Core test configuration is selected by the case fixture; shared defaults,
compute kernels, golden and precision thresholds remain unchanged.
