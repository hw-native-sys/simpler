# Repository operator and complete-layer acceptance

Use these entry points when the native DSv41 sources are integrated under
`tests/st/wse/host_build_graph/dsv41/`. Run from the selected Simpler checkout.
This is the numerical/protocol regression path. It does not replace the real
memory capture, split Perfetto views and four-report acceptance when requested.

## Prepare one reproducible external work directory

Record Git HEAD, dirty state, `pto_isa.pin`, Python/compiler versions and source
hashes before testing. Use the checkout-local `.venv`. After a commit or rebase,
rebuild the installed bindings; they check source HEAD. Keep HEAD fixed until
all resource subprocesses exit, including when only documentation is committed.

```bash
.venv/bin/python -m pip install --no-index --no-deps --no-build-isolation \
  --config-settings=build.targets=build_package_wsesim -e .
mkdir -p /tmp/dsv41-acceptance/tmp
export TMPDIR=/tmp/dsv41-acceptance/tmp
export PYTEST_ADDOPTS='-o cache_dir=/tmp/dsv41-acceptance/pytest-cache -o tmp_path_retention_count=100 -o tmp_path_retention_policy=all'
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PTO_CPU_NUM_THREADS=1
export DSV41_FIXTURES=/tmp/dsv41-acceptance/generated-inputs
```

Paths are examples; use caller-selected external directories. `TMPDIR` and
`PYTEST_ADDOPTS` are inherited by the ordinary pytest resource subprocesses;
parent-only `--basetemp` and custom options are not automatically forwarded.
Retain every child workspace until its evidence has been collected: pytest
normally keeps only the last three numbered session directories, which can
delete a completed layer while later operator jobs run. The retention settings
above preserve the entire batch; use a work root specific to the invocation.
Avoid adding a second test launcher or patching the shared scheduler.

The local `dsv41/conftest.py` builds the independent
`tests/st/wse/configs/l25_c1_reuse_30core.json` profile before initializing
Workers, using `tests.st.wse.build_profile`. Keep its Host cache/libraries
separate from the canonical 36-Core model. Check the recorded `profile.json`
for the selected JSON/hash, actual binary paths/hashes and unchanged canonical
binaries. Each allocated test also writes `topology.json`: Core0-29 exist,
Core30 is rejected, and Core29 passes a real read/write roundtrip. Check native
per-device `wse_sram.json` records show `[30, 4]` on all four reticles.

Choose one aligned quartet in a shared home GM domain, such as 0-3 or 4-7.
Logical reticles and child indices remain 0-3; actual group members and memory
bindings must use the allocated physical device IDs. Include a real 4-7 run
when changing placement/mapping. A mixed-domain quartet is rejected.

## Accept each standalone operator first

Compile the checked-in `kernels/incore/` and `kernels/orchestration/` through
that operator's `program.py`; `test_<operator>.py` is its necessary test entry.
The layer imports the same native programs, not a separate mathematical port.

```bash
.venv/bin/python -m pytest tests/st/wse/host_build_graph/dsv41/operators \
  --platform wsesim --device 0-7 --max-parallel 2
```

For one component, select its directory, for example
`tests/st/wse/host_build_graph/dsv41/operators/wo_projection`, with
`--device 0-3 --max-parallel 1`. Current WO bindings select physical Devices0-3;
a skipped 4-7 case is not placement-remapping acceptance.

The current ten components are `hc_qa`, `qa_norm`, `window_qkv`, `window_cache`,
`c1_reuse_fa`, `wo_input`, `wo_projection`, `hc_ffn`, `gate` and `ffn`.
Read their checked-in `CASES`; the initial integrated set has eleven pytest
functions and 47 case executions, including standalone and fused QA norm.
Counts must be recorded for the tested revision, not treated as an eternal API.

Require all original-size cases, actual input/weight hashes, original numerical
tolerances and exact discrete fields. Keep the independent original NumPy
references separate from candidate arithmetic. Inspect each case's result JSON
and saved arrays: a passing compile or one pytest wrapper does not prove that
all internal cases ran. Validate distinguishable generations using the same
Worker/buffers and original zero/nonfinite/tail/empty/remapped cases where
provided. Preserve every required gathered/allreduce replica.

Apply the [verification-fidelity audit](operator-validation.md#verification-fidelity)
to original cases, final checks and Host tests before executing them. Keep
original numerical results separate from added platform/protocol results.

Check actual placement and protocol evidence as well as values. Current WO,
from kernel-lib `905c503cf`, requires 16 producers and 20 output/reduction
owners per reticle, all 64 distinct partial publications and all 80 compact
output shards. It has no full reduction replicas or separate gather. Preserve
the original whole-output ratio precision check instead of introducing an
obsolete replica requirement. C1 requires exact fetched/decoded records,
local SRAM ownership, ordered groups and all four reticles participating in
one attention invocation. Preserve originating stderr and close a failed Worker
before retrying; do not classify a candidate failure as a numerical pass.

## Connect and accept the complete L25 chain

Provide the external run root containing genuine verified
`layers/l20_c1_full/run/` and `layers/l24_c1_reindex/run/` producers, their
execution/verification records, actual output bytes and exact-byte references.
Set `DSV41_RUN_ROOT` to that real directory. Never generate fake predecessor
records, silently substitute NumPy outputs or reuse an unrelated cache run.

```bash
export DSV41_RUN_ROOT=/path/to/verified-predecessor-runs
.venv/bin/python -m pytest \
  tests/st/wse/host_build_graph/dsv41/layers/l25_c1_reuse \
  --platform wsesim --device 0-3 --max-parallel 1
```

A missing predecessor root skips the layer test; a skip is not acceptance.
Malformed outputs, altered references, wrong source layer, or incompatible
L20/L24 execution provenance must fail. The independent reference is recomputed
from the same original inputs, not taken from candidate terminal arrays.

Review `layers/l25_c1_reuse/program.py`, its pipeline modules and `Session`.
One actual Worker must execute the complete chain, connecting real producer
SRAM outputs to consumer inputs through native bridges. Host uploads initialize
private inputs/weights and static transfer metadata; Host/NumPy must not
recompute or upload intermediate numerical payloads. Check every bridge's
source/destination fields, physical endpoints, byte ranges and buffer lifetime
against `device-dataflow.json` and native DMA/group records.

Require all of the following from one complete run:

- `execution-ledger.json`: every actual native phase covering the selected logical source
  entries in one session, with measured times and complete four-Device dispatch
  records. Derive the expected count from the actual schedule: 58 non-WO calls
  plus `sum(len(wo.phases(stage)) for stage in range(len(wo.STAGES)))`. The current
  WO schedule contributes two calls, giving 60, including explicit publish/consume
  phases for six bridges. The previous 65-call results are historical evidence;
  the modified full layer is unverified until a fresh complete run passes. Disclose
  this decomposition rather than claiming unchanged native entry boundaries. Keep ordered
  stage coverage checks; count alone is insufficient. No stages may be spliced from separate runs.
- `results.json`: every one of the 110 original terminal fields passes its
  original shape, dtype and floating/exact comparison. Partial cache/attention
  runs and ten independent initialized operators are not a complete chain.
- `internal-replicas.json`: all 33 current post-run read-only checks pass, including
  source-required replicas, all 64 distinct WO partial publications, all 80 WO
  output-to-HC-FFN bridges and actual cache/FA/Gate/FFN bridges. Derive changes
  from source contracts, not from a desired historical check count.
- The C1 attention stage has one four-device grouped invocation, 20 active
  Cores/80 PEs per reticle and four ordered 20-PE head Groups per Device,
  IDs0-3, each with twenty complete rounds. Selection-header gathering uses
  two local 40-PE token Groups, IDs0/1, in its separate invocation. Inspect real entry intervals and group leases. Reject an
  artificial reticle0/1 batch followed by reticle2/3; distinguish OS skew from
  a program-imposed dependency and never shift timestamps to imply overlap.
- All four actual devices expose the selected 30-Core/4-PE model. Confirm
  logical/physical mappings and input/output ownership rather than relying on
  the source JSON or final numbers alone.

After standalone acceptance, a final integrated sweep exercises the standard
resource dispatcher and inherited external paths:

```bash
.venv/bin/python -m pytest tests/st/wse/host_build_graph/dsv41 \
  --platform wsesim --device 0-7 --max-parallel 2
```

At the initial integration this schedules twelve resource jobs: eleven operator
functions and one full layer. Read every resource PASS/FAIL line and preserve
child logs; the parent can print `no tests ran` because it delegated execution.
Record exit status and all per-case results, not that footer alone.

## Clean source and scoped delivery

Snapshot the source file set/hashes before collection and compare after build,
execution and packaging. ST contains only source, small static contracts and
necessary independent reference/test support. No `build`, cache, fixture,
probe, raw records, logs, captures or reports may appear in the source tree.
Check `git status` and that shared runtime/default configuration files remain
unchanged. Keep work records and reproducible commands externally.

For repository regression, report numerical/protocol scope accurately. For
simulation reports, use the current ordinary run's native DFX/sync records for
deployment, separate kernel/execution swimlanes, results and archive delivery.
Ordinary swimlane records are not a full application-memory recording.

Enable DynamoRIO and native per-access replay only on an explicit request.
Validation, whole-layer swimlanes and the four report entries do not enable it.
In ordinary mode the memory HTML entry states not collected; numerical/protocol
and split-swimlane acceptance remain independent. Keep standalone and composed
layer batches separate, and export no source/build/fixture/raw logs.

For native barrier-sidecar validation without DynamoRIO, export the existing runtime diagnostic settings `SIMPLER_WSE_CAPTURE_SYNC=1` and `SIMPLER_WSE_CAPTURE_MEMORY=0`, plus a fresh UUID hex `SIMPLER_WSE_MEMORY_CAPTURE_ID`, before the ordinary pytest invocation. Record this as a native diagnostic ID, not application-memory capture. Verify the actual `wse_barriers.*.jsonl` headers/footers and the native `group_trace` diagnostics; `output_prefix` alone is insufficient on the current groupsync baseline.
