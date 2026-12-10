# DSv4.1 native WSE system tests

This directory contains the native LINX implementations migrated from
`wse-kernel-lib` revision `d5ea5eec30e377f84c153164c7e4df2ad2767a6d`.
WO is independently migrated from `905c503cf3446ca451de3b11add676dc61c4757e`:
one `project_wo` source entry, 64 K128 producers and 80 directed H64 output owners.
It has no complete-output replicas or all-gather. Its original precision rule is
`atol=1e-2`, `rtol=1/128`, with at most a 0.005 failing-element fraction.
Other components retain their declared source revisions. The original kernels,
deployments and independent NumPy references define the arithmetic, entry boundaries,
ordered collectives and required replicas.

## Source layout

- `operators/<name>/kernels/incore/`: computation and PE synchronization.
- `operators/<name>/kernels/orchestration/`: Core placement and system groups.
- `operators/<name>/program.py`: reusable native compilation and Host bindings.
- `operators/<name>/test_<name>.py`: original-size cases and reuse checks.
- `layers/l25_c1_reuse/`: a single-Worker composition of the same operators,
  native device bridges and complete terminal/replica checks.
- `reference/`: independent original NumPy arithmetic and deterministic inputs;
  deployment framework dependencies have been removed.
- `common/`: scoped external workspace paths and physical group mapping.

WO retains its original verification filenames beside its native adapter:

| Original kernel-lib file | Native file relative to this directory |
| --- | --- |
| `models/dsv41/operators/wo_projection/kernel.cpp` | `operators/wo_projection/kernels/incore/kernel.cpp` |
| `models/dsv41/operators/wo_projection/deploy.py` | `operators/wo_projection/program.py` input packing/bindings and `kernels/orchestration/project_wo.cpp` placement; a necessary split across native Host/C++ APIs |
| `examples/dsv41/operators/wo_projection/application.py` | `operators/wo_projection/application.py` |
| `examples/dsv41/operators/wo_projection/golden.py` | `operators/wo_projection/golden.py` |
| `examples/dsv41/golden/projection.py` and input/encoding helpers | Corresponding `reference/<original-name>.py` files |
| `examples/dsv41/cases/wo_mx32_boundary/{application,golden}.py` | `operators/wo_projection/cases/wo_mx32_boundary/{application,golden}.py` |
| `tests/test_dsv41_golden_contract.py` | `tests/ut/py/wse/dsv41/test_dsv41_golden_contract.py` from the repository root; WO owner-slice and scoped reference-dependency contracts only |

`operators/wo_projection/program.py` adapts native compilation, launch and
output collection. It executes the retained `application.example` and registered
original final checks. `application.build_spec` describes the native sources;
the original deploykit build/deploy interface is replaced by this native binding
and C++ orchestration. Additional adapter checks live in
`tests/ut/py/wse/dsv41/test_wo_application.py`. They are Host checks, not simulated
operator numerical evidence. The two original cases and the boundary alias have
ST entries; the alias reuses `native_grouped_projection`, not a third independent
input. The old renamed WO reference and independent validator are not retained.

The ten components are `hc_qa`, `qa_norm`, `window_qkv`, `window_cache`,
`c1_reuse_fa`, `wo_input`, `wo_projection`, `hc_ffn`, `gate` and `ffn`.
Static layout/placement contracts remain with their kernels. The layer shares
these components and adds its fused front entries and device bridge.

## Model and physical placement

Tests explicitly build `tests/st/wse/configs/l25_c1_reuse_30core.json` in an
external directory: four reticles, thirty Cores per reticle, four PEs per Core.
The canonical thirty-six-Core model and its libraries remain unchanged.
The current WO integration selects `--device 0-3` for standalone and layer runs.
Other components can select an aligned contiguous quartet such as `--device 4-7`.
These devices share one home GM domain. Python child indices remain 0 through 3;
Host orchestration rebases logical reticles and ordered group members onto the
actual physical devices. Mixed-domain quartets are rejected.

C1 attention submits all four Devices together, with four local twenty-PE
head Groups per Device. Selection gathering uses two local forty-PE token Groups.
Each Device independently owns Group IDs0-7; shared GM does not merge them.
No Host completion boundary serializes ready Device pairs. Unavoidable cross-Device
collectives use explicit publication/consumption phases. The mixed-revision layer
currently has 60 native invocations: 58 non-WO calls plus
`sum(len(wo.phases(stage)) for stage in range(len(wo.STAGES)))`, currently two.
The full layer is **UNVERIFIED** for this schedule; previous successful
sixty-five-call runs are historical evidence and do not establish current acceptance.
All 110 layer terminal fields and each component's current replica contracts remain
acceptance requirements. WO checks all64 distinct partial publications, all80 compact
outputs and their exact bridge to HC-FFN; it does not require obsolete complete replicas.
WO's standalone placement currently selects physical Devices0..3 and twenty Cores
per Device. Its four Device-local PE lanes publish once before the cross-Device
completion boundary; consumers then DMA each rank's block into their own SRAM.
Completion of every consumer precedes shared-mailbox or staging reuse.
Each bridge publishes to shared home GM,
completes the four-Device producer invocation, then explicitly DMA-pulls into
consumer-local SRAM before its consumer invocation acknowledges reuse.

## Run tests

Install the checkout into its local `.venv` as described in the repository guide.
Rebuild bindings after a Git revision changes, then keep HEAD fixed while testing.
Use external directories for every generated file:

```bash
mkdir -p /tmp/dsv41-work
export TMPDIR=/tmp/dsv41-work
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PTO_CPU_NUM_THREADS=1
export DSV41_FIXTURES=/tmp/dsv41-inputs
.venv/bin/python -m pytest tests/st/wse/host_build_graph/dsv41/operators \
  --platform wsesim --device 0-3 --max-parallel 1 \
  -o cache_dir=/tmp/dsv41-pytest-cache
```

For the layer, also set `DSV41_RUN_ROOT` to an external directory containing the
real verified `layers/l20_c1_full/run/` and `layers/l24_c1_reindex/run/` producers,
including their execution/verification records and exact-byte references.
Missing predecessors skip the layer test; invalid provenance fails it.

```bash
.venv/bin/python -m pytest tests/st/wse/host_build_graph/dsv41/layers \
  --platform wsesim --device 0-3 --max-parallel 1 \
  -o cache_dir=/tmp/dsv41-pytest-cache
```

The pytest work directory holds isolated runtime builds, kernel builds, generated
inputs, expected/actual arrays, stage records and results. Test collection has no
build or fixture-generation side effects. Nothing is written into this source
tree. Reports and optional captures are generated externally by the validation
workflow, not stored or rendered by these tests. Native wsesim measurements are
functional simulation observations, not hardware cycle or bandwidth predictions.
