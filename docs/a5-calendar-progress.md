# A5 Host Build Graph Calendar progress

[Issue 3567](https://github.com/hw-native-sys/simpler/issues/3567) covers local
multi-rank programs where a waiting task can occupy the last lane needed by
a peer's publisher. This protocol requires matching PyPTO orchestration and
Simpler runtime builds. Recompile orchestration objects after changing the
Host ABI.

## Declaring dependencies

In PyPTO, a gather that reads data from a local publication and needs room
for an earlier exchange can declare both dependencies on one SPMD scope.

```python
for worker in pl.spmd(
    tp, deps=[published], resource_deps=[comm_ready], calendar_port="gather_peers"
):
    gather(worker)
```

* `deps` and inferred tensor dependencies require completion. They determine
  input readiness and tensor lifetime.
* `resource_deps` identify earlier ordinary task handles on this rank.
  The runtime copies the IDs, removes duplicates and retains any overlapping
  completion edge. No device wait is added for a resource edge. The two
  endpoints must share an ordinary phase. A graph shell or a graph-internal
  handle cannot serve as an endpoint.
* A fused peer exchange publishes on the designated blocks before their
  blocking waits. Use `sync_start=True` for the whole cohort. An oversized
  synchronized cohort is rejected even when several ordinary batches would fit.

The generated Host declaration assigns each port one `CalendarPortRole`
value. `Publish`, `FusedPublish` and `Receive` are mutually exclusive.
A fused exchange uses a separate declaration for each role. Compile the
matching PyPTO generator and Simpler headers together.

The generated Host rank loop uses a single
[controlled group](worker-manager.md#controlled-calendar-groups). The declared
workers must cover the ordered domain, and buffer identities must refer to
the actual allocations. If completion does not include final consumption,
transfer completion and visible signal reset, the program cannot use this
retirement contract.

## What the runtime checks

The planner tracks admission separately from data readiness. It reserves
compatible lanes for outstanding predecessors while placing the current
batch. The encoded cold template checks lane order, barriers, relay and
collect boundaries, communication blocks and progress layers. The training
path checks the executable row order with its local event graph. Only
layouts satisfying the common progress ordering can be combined.
Both checks reject a predicate or an unsettled deferred completion
on a path to a protected operation. An independent branch can still run.

An unproved cold plan or missing member fails preparation before launch.
On a local version miss the whole group repeats the port check. A cache hit still needs current
window leases and a new permission for every worker. Uncertain completion
quarantines the underlying slots, even through other domain aliases.

## Independent PGO within a communication group

During cold preparation the coordinator verifies the declared participants,
predecessors and matching publish and receive routes for each logical round.
Each rank checks its physical schedule against the same ordered rounds.
A publication must be able to reach its round before a receive from that
round can release a lane. Fused publishers contribute at entry and must
publish before blocking. At a phase boundary, all later publications must
belong to rounds after the preceding waits.

The shared ordering lets ranks choose different physical schedules. Any
cross-rank wait follows a declared round. A cycle through multiple ranks
would have to return to an earlier or equal round, which the local progress
checks exclude. This relies on complete declarations, correct signal
semantics and the lifetime guarantees above. The proof edges impose no
additional device waits and carry no predicted time.

Each rank keeps the validated phase boundaries and searches within each
phase. It measures local row occupancy and deferred completion, scores
the original layout and the placement variants, and checks any measured
lane refinement with the same protocol replay. A candidate must pass the
progress checks and strictly reduce predicted local completion time. Peer
clocks, costs, candidate lists and scores do not enter this decision.
The generated port declaration can include timing fields. Simpler ignores
them for selection, identity and route exchange.

The group requests one sample by default. Zero disables training. With
three samples the rank retains one complete least-delayed observation per
synchronous cohort and the first observation for other tasks. It rejects
a layout that would regress any original observation on that rank. When
an observation is missing or inconsistent, or no candidate improves the
prediction, the rank keeps the certified layout for that phase. Other
ranks can still change theirs.

### Proof identity and plan reuse

Only cold preparation exchanges declarations. The parent keeps eight recent
proofs for each ordered group, registration and storage layout. Each rank
publishes one byte indicating which proofs still match its local version
and inputs. The newest proof present on every rank wins. The dedicated
status byte remains readable through retirement, including while a peer
starts exchanging cold declarations. Reusing an idle exchange mapping
requires a closed attempt with no remaining borrowers.

The local proof records the outer hash, exact ordinary task structure,
resource edges, communication fields, policy and ordered Graph calls.
The runtime checks the live ordinary fields against an immutable snapshot.
A fingerprint only indexes candidates. The comparison runs outside the
cache lock. A Graph call contributes its callable-local interned Config ID
and Calendar bucket. The Config registry checks both type and equality.
The proof never copies Graph bodies. A missing private proof, an evicted
scope, a changed route or a version mismatch can force the whole group
to revalidate its ports.

The proof owns no observations. A controlled outer bucket owns its fixed
ordinary phases. Graph plans use independent (Config ID, Calendar hash)
buckets. A miss in one scope preserves other trained plans and partially
collected batches. For example, switching from A1/B2/A1 to A1/B9/A1
rechecks the composition, reuses the ordinary and A1 plans, and samples
only B9. When A1 is cold, both calls use the same plan and only the last
call supplies feedback. With caching enabled, all PGO modes reuse
published tables. On a miss, `graph_only` stores static ordinary tables
and `disabled` stores static tables in both scopes. A non-training bind
can borrow an in-flight seed without consuming samples. A Worker or
registration opt-out bypasses plan caching. All modes require a valid
communication proof and fresh launch authorization.

`SIMPLER_HBG_CALENDAR_DFX_ENABLE=1` records immutable reference structures
for new buckets and checks existing ones before publication. Reusing an
unrecorded bucket after turning DFX on fails preparation. A changed field
under a recorded key reports the first difference. Either failure leaves
the previous plan available to a subsequent valid bind.

The orchestration runs once. A temporary counter shortage resumes the same
binding without a second exchange or sample. If background sample storage
was unavailable, the resumed bind retries the allocation and retains the
original feedback callbacks. If a completed predecessor retains the last
counter for HOST output, the worker delivers that result before retrying
the parked group. Launch still requires authorization on every rank.

### Retained memory

Each worker process shares a 256 MiB controlled Calendar payload budget
across callables. Admission counts the capacities of retained key, plan,
wait, prefix, template, image, feedback and observation buffers. The LRU
limits per callable are 128 proofs, 128 outer buckets, 512 Graph buckets,
256 phase templates and eight range images. The byte budget applies even
when a three-sample batch remains incomplete. An in-use plan or callback
keeps its charge after eviction. A late callback cannot recreate an
evicted bucket.

Under pressure, admission releases reconstructible images and templates
before proofs and plan buckets. A table too large to retain can still run
once after validation. Missing sample storage or a rejected optimization
keeps the certified plan. Eviction leaves window leases and quarantine
records under the control of the parent.

Each onboard runner allows 128 MiB of private sample HBM, including
alignment padding. A block stays charged until a successful free or a
confirmed device reset. With one worker process and one runner on a card,
these limits apply once. Count each additional process and runner on a
shared card separately. These are incremental payload limits. Process RSS
also includes allocator and container overhead, transient scoring workspace,
code, application buffers and resident shared pages. Ordinary execution,
profiling and application device allocations have separate lifetimes.
The exchange reserves 512 KiB of address space per member for payloads.
Page residency depends on the bytes touched.

## Diagnosing a run

* `UNPROVEN` indicates a rejected physical proof, contract or version.
  For a round mismatch, compare the reported predecessor and participant
  mask with the expected values. A late publication identifies the phase,
  task and last round waited on by an earlier phase.
* Compare `baseline` and `chosen` in `A5 Calendar local` for each rank
  and phase. A new group version alone does not imply a layout change.
* `A5 Calendar probe` gives the group result and reason. A missing local
  scope appears as `outer` or `graph`. Other reasons include `unpublished`,
  `version`, `structure`, `peer` and `budget`. `lock_lookups` counts fixed
  key lookups. `unlocked_compares` counts exact snapshot comparisons.
  `graph_copy_bytes` counts Graph phase storage copied for feedback.
  `host_bytes` and `host_peak` measure controlled payload admission.
  `A5 Calendar memory` reports private sample bytes and the runner peak.
* Inspect each phase's `status` and `sample` alongside its physical plan
  fingerprint. `BUILD` creates a seed, `REUSE` shares a repeated Graph
  invocation, `TRAIN` evaluates a batch and `HIT` uses a retained plan.
  `BYPASS` rebuilds by policy and `BUDGET` reports a memory fallback.
* `node.activate` reports commit status, bytes and exchange time.
  `chip.calendar_permit` reports mappings, synchronization points and
  waits. Proof hits send one status byte per rank and zero port,
  candidate or timing bytes. Each invocation consumes a fresh permit.

The CPU suite `test_a5_hbg_calendar_tp8` checks deadlock witnesses,
validates reconstructed port declarations across eight ranks and replays
cold and independently selected layouts against an explicit peer-signal
reference. A two-rank case also replays all nine combinations of cold,
locally selected and lane-refined tables. The replay uses synthetic row
timings. `CalendarGroupBind.*` exercises local fallback, budget pressure,
partial batches, fixed phase boundaries and repeated launches.
The A5 simulator test `tests/ut/py/a5/test_calendar_group_sim.py` checks
publication, consumption, reset, a scalar change on one rank and rejection
of mismatched routes in two worker processes.
