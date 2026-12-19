# Host-only native region regression and lifetime review package

Pinned simpler: `64b7560b1de20e1148488122798dabb8c1733a19`.
The ABI comes from `python/bindings/task_interface.cpp`, `AclRuntimeApi`, its
`LocalAclMemLocation`, `LocalAclPhysicalMemProp`, `LocalAclMemAccessDesc`, and
`import_onboard_region` / `vmm_release_collecting`. No installed CANN headers or
hardware are used. These are the binding's local CANN-compatible layouts, not a
claim about all CANN releases. C static assertions require location size 8,
physical-property size 32 with reserve offset 24, and access-descriptor size 24.

## Resolver and behavior

`verify_abi.py` extracts the resolver manifest from the pinned checkout and
compares the complete ACL export set of every built variant. The literal list:

```
aclInit aclrtSetDevice aclrtGetDevice aclrtGetCurrentContext
aclrtSetCurrentContext aclrtMemcpy aclrtMemGetAllocationGranularity
aclrtMallocPhysical aclrtFreePhysical aclrtReserveMemAddress
aclrtReleaseMemAddress aclrtMapMem aclrtUnmapMem aclrtMemSetAccess
aclrtMemExportToShareableHandle aclrtMemImportFromShareableHandle
```

`aclInit` is the ABI-only success no-op. Device/context getters initialize outputs;
setters track state. Granularity is the host page size. Physical allocation uses
bounded memfds; import duplicates an inherited caller FD. The shareable integer
is a **test-only descriptor token**, not an ACL physical handle. Distinct imported
physical wrappers and reservations can alias the same backing. Real native copy
operations invoke checked `aclrtMemcpy` against live mapped ranges. Reservations
are PROT_NONE mappings; MAP_FIXED replaces only the stub's own reserved range.
Normal mappings are MAP_SHARED. Free closes only the owned duplicate. Export
returns that duplicate's numeric token. The allocation limit is bounded in source.
Every `aclrtMemSetAccess` call unconditionally prints the tripwire and aborts;
no variant disables this. All entry signatures match the source-derived manifest.

`build_stub.sh` builds normal, import_map, close_unmap, private, no_dup,
wrong_close, leak, release_forget and shadow_alias from the same C source with fixed compile-time test modes.
No product source is changed. Native-edge variants call the tripwire only after
validation at MapMem or UnmapMem. Other faults are real borrow/wrong-close/leaked
FD and private-map behaviors, not synthetic successful observations.

## Model, controller and evidence

`protocol.transition` is the expected transition relation, separate from C traces.
Expected import/reserve/map acquisition frontiers are literal in `driver.py`.
Map failure still attempts UnmapMem, which returns 1 because it never mapped;
release and free must continue. The exact owner diagnostic is peeked repeatedly,
taken once, then absent. Fault disable does not clear traces, resources or hit
counts. Same-child recovery appends transitions and reuses no live resource ID.
Each new trial has its own owner and backing identities.

An uninjected controller owns distinct memfds and seeds deterministic payloads.
Fresh exec children alone receive LD_PRELOAD/LD_LIBRARY_PATH. A warmup exercises
native import, copies and cleanup before a ready checkpoint. Interactive JSONL
commands have strict sequence/command acknowledgements and bounded selector
waits. Every quiescent response includes child fstat/pread inventory, reconciled
with controller stat/readlink of `/proc/<pid>/fd` and independent open/pread of
those exact kernel entries. No ptrace or kcmp is required. Missing /proc access
is failure, not skip. Matching device/inode means backing identity, not proof of
the same open-file description. IPC does not use sleeps or timing benchmarks.

The retained-caller trial requires exactly one new entry for imported backing,
and after native close, repeated close and owner destruction the baseline entry
inventory returns. The recycled-caller trial closes the caller entry and dup2s a
distinct sentinel to that exact number; the owned import entry, native copies,
external common bytes and sentinel bytes must all obey their separate predicates.
Ownership variants fail before child exit at `owned-duplicate-missing` or
`ownership-close`, not from an arbitrary crash. Mutant warmup uses a distinct
throwaway backing, so even its faulty cleanup cannot substitute for a tested
backing's baseline relation. Baseline entry content hashes are updated from
controller pread when legitimate writes change backing bytes.

The relay holds independent exec importers live simultaneously. Commands and
acknowledgements order bidirectional native writes, peer reads, controller reads,
peer close/exit, survivor reads, another child's reached acquisition failure and
same-child recovery. Recovery first reads common committed bytes without writing
them; independent writes use a distinct memfd. Both close orders are exercised,
with stable survivor identities and another fresh exec after the survivor exits.
All child pipes, processes and controller descriptors use finally/context cleanup;
intentional controller failure tests the interruption cleanup path too.

## Checklist mapping

- import_clean: native import resources/arguments, kernel duplicate, native read,
  owner destruction and external bytes.
- close_clean: retained owner, explicit native close, exact cleanup transitions,
  repeated close and subsequent destruction.
- stub_armed: typed direct grant, dladdr/library hash/identity, diagnostic SIGABRT.
- abi_surface: source resolver versus every export set, compiled local layouts,
  initialized live-path outputs and native roundtrip.
- native_grant_sensitivity: real same-source MapMem and UnmapMem grant variants;
  exact ordered provenance/phase/edge/diagnostic sequence, destructor wrong-phase
  and direct-grant wrong-cause controls, direct tripwire for every variant.
- acquisition_rollback: each reached acquisition frontier, owner reports,
  descriptor census and no-reset same-child recovery.
- live_sibling_recovery: each frontier with distinct live sibling backing,
  stable native identities and bytes, independent recovery and both close orders.
- shared_backing_visibility: external pread, bidirectional aliases, distinct token,
  native close then fresh exec; real private-map contrast must complete local
  read/write/close before failing external bytes.
- fd_ownership: warmed kernel/child entry reconciliation, retained caller,
  recycled caller/sentinel, repeated cleanup and reached failure/recovery;
  real no_dup, wrong_close and leak rejections.
- cross_process_lifetime: acknowledged overlapping relay described above.
- oracle_negative_controls: asserted malformed report, causal trace, provenance,
  signal, missed transition, wrong identity/bytes/FD and acknowledgement rejection;
  real mutation executions are also run in their owning matrix sections.
- parent_isolation: repeated complete unreported matrix work, unchanged environment,
  uninjected loader, identical controller FD inventory and reaped child inventory.
  It does not recursively invoke its reporter or emit additional contract records.

Normal run.sh has the sole top-level emitter. Each completed assertion failure
becomes its own semantic FAIL and does not stop unrelated completed checks; a
complete report exits zero even with FAIL records. Interruption outside completed
case handling is nonzero. The allowed pytest module fixes a literal independent
expected registry and asserts duplicate/missing/unknown/malformed/interrupted
rejection. A well-formed semantic FAIL is valid reporting, never acceptance.

## Protocol repair in v2

The ledger-backed first family is unchanged. Local counterexecutions in round
r006 showed that its identity check accepted an empty or truncated identity and
accepted bool as an integer; numeric equality also allowed bool/float sequence
acknowledgements. This version requires exactly the native registry handle,
reservation address and physical wrapper identity, each a strictly positive
integer, and validates both observed and expected values. Acknowledgement
sequences, including the ready sequence, must be nonnegative integers, not bool
or float lookalikes. Both the runtime negative-control executor and parametrized
worker pytest assertions reject malformed shapes, types and numeric coercions;
ordinary identity and ready/action acknowledgements remain positive controls.
These are candidate observation-schema repairs, not a new independent oracle.
No contract label, native behavior variant or reporting threshold is added.

## Kernel mapping conservation

This family starts from the preserved e000017 artifact and retains its complete
report registry and existing semantic assertions. `vma.py` parses live
`/proc/<pid>/maps` in the uninjected controller, using numeric major/minor/inode
from the controller's own memfd fstat, not pathname spelling. It compares
address/offset/permission/backing extents after normalizing contiguous splits
and merges. Every expected live alias must have complete `rw-s` coverage with
offset zero at its reservation start. The complete mapping inventory for each
controller backing must equal the expected surviving extents, including multiple
aliases of one backing. Closing every child FD is not sufficient.

`mapping_witness.py` owns the expected interval table. After warmup, the child
arms two dedicated inherited pipes. C emits fixed-size bounded phase packets for
every successful reservation and release, then blocks for an acknowledgement.
The controller reads maps while native execution is blocked and always releases
the handshake before reporting a discrepancy. Reservation ranges therefore
remain observed even when MapMem fails and cleanup happens before import returns.
Successful trace deltas must match observed reserve/release packet counts; a
missing acquisition range is an error, never proof of cleanup. A release sample
is taken immediately after the actual release munmap and before bookkeeping
removal. The agent also calls a prebound checkpoint directly after native close
returns and directly after owner destruction, before preparing its JSON reply.
The owner remains retained during explicit close. Repeated close and destruction
must preserve the same no-residual relation. Suspected address reuse is reported
explicitly as `residual_or_range_reuse`, never filtered away.

Normal peers reconcile the mapping table at acknowledgements and at release,
close-return and destruction checkpoints. This covers reached map rollback,
no-reset recovery, both sibling close orders, legitimate aliases, and the existing
overlapping-peer relay. Every peer's maps are read independently; checks on one
peer never substitute for survivor observations. Acquisition faults before any
successful reservation require no range, consistent with the pinned source.
Reserve-phase snapshots are checked as anonymous private PROT_NONE reservations,
not incorrectly checked as live shared mappings. Private-map and ownership/grant
countercontrols keep their prior causal
discriminators: mapping validation is disabled for those variants rather than
rejecting the private control before its successful local read/write/close.
All required proc observations fail diagnostically if unavailable.

`driver.mapping_controls()` runs native normal, release_forget and shadow_alias
trials without emitting report records. The first mutant omits only release's
munmap while still clearing metadata; the second creates one bounded untracked
MAP_SHARED alias at a kernel-chosen address. Neither changes the unconditional
grant abort. Passive checkpoints do not reject either mutant early. Each must
first complete the preserved import/resource transition, owned duplicate,
native read/write/readback, recycled caller FD, explicit close, repeated close,
destruction, owner cleanup, descriptor baseline and external-byte predicates.
After recycling the caller and freeing the duplicate, no child FD for the tested
backing remains. Only then apply the stored post-native-close maps observation,
while the importer is still alive: release_forget must fail
`residual-reservation`; shadow_alias must fail `unexpected-backing-extent`.
Loader errors, crashes, phase omissions, timeouts and FD discrepancies cannot
count as those intended rejections. The normal trial must pass the same oracle.
These executions are recorded as `mapping-control-old-predicates-pass`,
`expected-rejection` and `mapping-control-complete`. Warmup uses unrelated backing;
its state is not used to certify cleanup of the controller's tested backing.

The additions belong to existing close_clean, acquisition_rollback,
live_sibling_recovery, cross_process_lifetime and oracle_negative_controls work;
there are no new report names. Worker `test_comm_kernel_vma_conservation.py`
executes positive split/merge and surviving-alias cases and asserted rejection
for gaps, wrong device/inode/offset/permissions, hidden aliases, residual ranges,
missing/malformed maps and missing native checkpoints. Runtime self-tests execute
the same interval controls. Complete raw maps, expected extents, released ranges,
pids, phase IDs, commands and native/FD observations are in
`tests/vmm_stub/.build/evidence.jsonl`. The round handoff preserves these before
teardown and records old/new outcomes and source equivalence of the retained
predicate helpers. These are actual candidate-controlled host diagnostics, not
ledger measurements or independently reviewed certification.

## Reservation-observation repair in mapping v2

The ledger-backed mapping family is unchanged. Its phase-count reconciliation
accepted missing, writable or absent reservation snapshots on a reached MapMem
failure because complete() skipped every reserve-phase sample. Later rollback
and clean acknowledgement snapshots cannot establish that acquisition was ever
observed. The round-r007 wave-two replay uses saved actual compiled-binding
map-failure/rollback observations and changes only the captured reserve snapshot:
the old observer accepts these defects, while this observer rejects missing or
writable interval coverage as `reservation-coverage` and a missing snapshot as
`vma-checkpoint-missing`. These altered observations are synthetic controls of
the candidate oracle, not new native surviving-mutant evidence or independent
verifier measurements.

`validate_reservation` requires complete anonymous, offset-zero, private
PROT_NONE coverage of the acknowledged reservation range while the native call
is blocked. A larger merged anonymous VMA and equivalent contiguous splits are
legal; no raw VMA-line count or absolute-address assumption is used. At this
phase the pending interval is excluded only from the shared-mapping expectation;
all already mapped aliases/siblings and backing extents remain checked. Every
reserve/release sample is validated during command completion, including a
reserve followed by failed MapMem and rollback before the Python reply. Missing
or invalid acquisition evidence therefore cannot disappear behind valid release
and final snapshots. Existing phase counts, descriptor predicates and native
cleanup assertions are retained. No C source, native agent, loader injection,
variant, report registry or native semantic predicate is changed.

A fresh public smoke also exposed a final-exit race: the child had completed
cleanup and exited normally, but the selector delivered checkpoint-pipe EOF
before the already written stdout exit acknowledgement. The old controller
raised `peer-ack-missing: exit`. Exit cannot generate native phase packets after
its required empty handle table; receive() therefore waits only on stdout for
that command. All active native commands retain checkpoint EOF rejection.
Missing or malformed exit acknowledgements and nonzero child exits still fail;
no child status is synthesized. Worker pipe tests force EOF to win selector
ordering and assert valid-exit acceptance, absent-exit rejection and active-command
EOF rejection. The stage's `exit-regression.json` records the before/after replay
and the original smoke transcript remains preserved, not overwritten.

Runtime self-tests assert anonymous split/merge acceptance and gap, permissions,
backing and offset rejection. Worker tests replay reserve/release completion with
a live sibling and a reached-map-failure trace, assert the intended negative
causes, and retain the corresponding positive control. The round handoff links
`reservation-regression.json` and its saved fixture to the original raw native
records, and preserves a fresh public-smoke transcript for review. Implemented
and tested does not mean independently reviewed; semantic status is UNREVIEWED.

## Native-output attribution

This family preserves exact e000019 as the old observer and adds an observation
channel rather than a report name. `mapping_witness.py` and `vma.py` are retained
byte-for-byte. Their phase/transition/descriptor/owner/byte assertions remain
active on the new checkpoint-decoy control. Earlier ledger-backed families are
not edited. Review status remains **UNREVIEWED**.

`abi_tap.c` is a separate forwarding preload, before the selected stub only in
exec children. Its signatures are the pinned resolver signatures. It wraps
MemImportFromShareableHandle, ReserveMemAddress, MapMem, UnmapMem,
ReleaseMemAddress, FreePhysical and Memcpy. It never wraps MemSetAccess or reads
stub lists, helpers, success strings or checkpoint packets. Checked RTLD_NEXT
resolution forwards every original argument; the wrappers return the delegate's
result and preserve errno. Failed outputs are not dereferenced. Successful
reserve outputs and imported physical handles are captured after the delegate
returns, while map/cleanup/copy events carry actual native input arguments.
`check_tap` verifies dladdr for every wrapper and delegate, mapped file paths and
both file hashes. These remain candidate-controlled provenance checks, not
independent authentication.

A separate inherited nonblocking pipe carries fixed-size versioned ABI packets
with child PID, monotonic event sequence and command epoch. Atomic bounded writes
never wait for a controller acknowledgement; overflow and missing channels abort
diagnostically. The selector services both ABI and old checkpoint pipes. On a
JSON command acknowledgement it drains the ABI channel before crediting the
command. Existing checkpoint handshakes remain unchanged: reserve kernel maps
are sampled before the successful reserve return is observable. The join buffers
those samples until that return arrives. Child warmup precedes tap initialization;
no unobserved warmup resource is credited to the tested controller backings.

`AcquisitionModel` requires complete source-derived native call sequences,
including failed MapMem followed by failed attempted UnmapMem, successful release
and free. It tracks actual physical handles, tokens and returned reservations
across command epochs. Every reserve/release packet must join one-to-one on phase,
address, size, token and command epoch. It checks actual reserved coverage in the
saved live maps and actual released intervals at release and command completion.
Successful import identities and actual native copy intervals must match this
state. Repeated close and destruction must have no extra returns. Existing VMA
normalization and whole-backing alias conservation remain active. Early mapping
or attribution enforcement stays disabled for the old private/ownership/mapping
countercontrols so their original intended discriminators are preserved.

`checkpoint_decoy` changes only a reservation immediately preceding the armed
one-shot MapMem failure. It reserves A for the binding and a fresh kernel-selected
anonymous B, reports B, reaches the real failed map at A, then unmaps B while
clearing metadata and freeing the owned duplicate. It deliberately leaves A
anonymous until process exit. No unowned address is overwritten; siblings,
recovery and warmup do not activate this mutation. No cleanup failure is made
permanent. The unconditional grant tripwire is unchanged in every variant.

`driver.attribution_controls` first executes a matched tap-disabled normal trial,
then tap-enabled normal and decoy trials with both close orders. Each preserves
all old assertions through reached failure, exact owner diagnostic consumption,
live distinct-backing sibling, no-reset recovery, native copies, external bytes,
explicit close/repeated close/destruction and FD baseline. Old mapping assertions
are enforced at every command. Only after that successful prefix does it replay
the stored independent ABI stream. Normal must accept; decoy must fail exactly
`native-reservation-provenance`, while the same importer is alive. A final live
maps observation must also show the actual A reservation still present. Synthetic
mutations do not substitute for this compiled-binding counterexecution.

Raw evidence extends the existing `.build/evidence.jsonl`: `abi-native-return`,
`abi-command`, `attribution-old-predicates-pass`, `attribution-native-leak-live`,
`expected-rejection` and `attribution-control-complete` include epochs, native
returns, old checkpoints/maps, resource/descriptor snapshots and process liveness.
`abi_selftest.py` and the allowed worker pytest module assert positive lifetime,
all failed-acquisition frontiers and no-reset recovery, split/merged reservation
maps, plus wrong address/size/token/command/epoch, missing/duplicate/reordered
returns/checkpoints, failed-output, cleanup, copy and driver-identity rejection.
The runtime negative-control case also executes the focused self-tests. There
are no added report names or changed automated thresholds. The stage handoff
records build/precheck/public-smoke and raw native evidence status separately;
implemented assertions are not claims of executed independent semantic review.

## Resource-scoped checkpoint token repair

The wave-one normal-path false rejection (e000021) occurred after importing a
distinct token while an earlier reservation remained live. Release checkpoints
used the mutable `expected_shareable` for the latest import, even when releasing
the earlier reservation. The ABI event and checkpoint agreed on address and size
but disagreed on the acquisition token. This is instrumentation misattribution,
not a demonstrated product failure or a reason to relax the token join.

Each reservation now captures its acquisition token when reserved. Both reserve
and release checkpoints use that retained token, including failed-map rollback.
The exported checkpoint helper retains its existing interface for non-resource
close/destructor markers. `AcquisitionModel` and every old predicate are unchanged.
The added worker regression runs typed acquisition/release calls in a fresh
preloaded child, keeps distinct-token reservations live together, and requires
release packets to retain their own original token and address after the second
import changes the expectation. The normal full compiled-binding sibling and
peer controls remain mandatory; the focused ABI regression is not a substitute.

The first repaired smoke additionally reached the intentional disconnected-peer
control, where ABI-pipe EOF raced the missing stdout acknowledgement. EOF had a
different error code from the existing checkpoint/stdout transport paths and
masked the expected absent-acknowledgement rejection. Native EOF now remains an
unconditional rejection under `peer-ack-missing`, with channel and EOF cause in
the detail. No channel is ignored, no missing packet is credited, and an
incomplete packet at a command acknowledgement still fails `native-packet-size`.
Focused worker assertions cover both rejection paths. Full native disconnect
and failure-reaping controls remain required.

## Generation-aware resource history equivalence

The preceding sections describe preserved earlier integrations. This family starts
from exact e000022, adds acquisition-generation tracking to `AcquisitionModel`,
and adds only `resource_history_equivalence` to the literal reporting registry.
The original checklist, controls and worker assertions remain required. Earlier
claims of unchanged models/registries apply to those historical integrations,
not this extension. The exact prior `abi_witness.py` is retained as
`legacy_abi_witness.py` for diagnostic replay only, never as the active observer.

Pinned `RegionRegistry::close` returns without ACL calls for an erased native
handle; `RegionHandle` destruction can call close again. Therefore a closed but
retained handle is a tombstone, not an owner of any later resource at its old
address. Each acquisition command epoch identifies a generation. Slots retain
native registry handle, owner, token, resource identity and explicit state;
reservations and physical wrappers are joined to that acquisition generation.
Address, physical-pointer and descriptor recycling are legal after release.
The live state, not raw-address membership, predicts cleanup. Existing strict
ABI/checkpoint, maps, FD, copy and rollback predicates remain in force.

`resource_history.py` enumerates bounded programs with retained A, explicit
close(A), import(B) on distinct backing at exactly A's released virtual address,
then inserted repeated-close(A) and optional destruction(A), followed by real
B copies and explicit close(B) while the child is alive. Normal allocator reuse
is required and checked; no fixed-address allocation or hidden live reservation
is introduced. Unreached reuse fails the experiment. The matched reference omits
stale interventions until after B closes. Common action summaries compare native
operation/return/size/offset/flags, resource states and copied bytes, normalizing
recyclable identities rather than erasing cleanup. Per-intervention assertions
require no ABI effects, unchanged resource snapshots and kernel FD inventories,
whole-backing mapping conservation, surviving native identity/payload, external
controller bytes and empty owner cleanup reports. Both close multiplicities and
both destruction placements are enumerated. All children remain bounded and
reaped through the existing Peer context manager.

The revised strict join and a separately written small temporal state machine
accept the same native histories. The exact legacy model must reject the reached
stale operation with `native-return-completeness`. A dependency-preserving reducer
retains original import, explicit close, replacement import and first stale
operation; reduced observed frames must still accept under both new checkers and
reject under the legacy model. This is causal reduction of an oracle false
rejection, not a product bug or independently discovered native mutant.

Synthetic replays replace a stale no-op's events with actual survivor cleanup,
omit a reached map return, swap cleanup owner slots and reuse a native registry
handle. Both checkers must reject for the documented intended reason; the
metamorphic detector must also reject inserted stale effects and missing survivor
cleanup. These are explicitly observation mutations, not additional native
faults. Worker `test_comm_resource_history_equivalence.py` also accepts legitimate
simultaneous virtual-address and physical-pointer recycling, asserts unreached
reuse rejection and verifies the bounded grammar. Existing actual native grant,
private-map, descriptor, mapping and decoy controls remain separate and mandatory.

Raw `history-native-complete`, `history-synthetic-rejections` and
`history-relation-complete` records extend `.build/evidence.jsonl` with full native
frames, reduced seeds, normalized action traces, retained/replacement identities
and importer liveness. The sole top-level emitter reports the relation only after
these assertions execute; assertion failures remain semantic FAIL. Repeated
parent isolation runs the history work too. Implemented/tested history relations
remain candidate-controlled and **UNREVIEWED**; neither agreement between these
checkers nor another PASS label supplies independent semantic authentication,
confirmation, an owner ruling or a repaired undisclosed disposition.

## Failure/recovery histories in the versioned extension

This version preserves the reporting registry and all original history programs.
It extends the same `resource_history_equivalence` relation, not the PASS count.
After verified replacement-address reuse, each acquisition frontier is reached
while the replacement remains live. The challenged program inserts stale close
before the failure, again after failed acquisition but before consuming its owner
report, and after recovery; destruction of the retained old handle is tested both
before and after the surviving live generations close. The matched reference
omits these stale interventions and runs the same reached fault, recovery, copies
and close order. Recovery-first and replacement-first close orders are separate
matched histories. Reuse is still checked, never assumed or skipped.

`recovery_interleave` requires the exact source-derived exception and failed
handle, attempted/successful cleanup deltas, fault hit, kernel FD baseline,
owner-scoped cleanup report and unchanged replacement identity/native bytes.
Disabling the fault changes no trace/resource state. Recovery imports the old
backing independently while the replacement uses the distinct backing; both live
resource identities and their kernel duplicates must remain separate. Native
writes and external controller reads check both backing objects. After the first
live owner closes, the remaining owner must still support native reads, followed
by explicit close/repeat-close/destruction and final kernel FD conservation while
the process is alive. The retained stale handle never owns recovery resources.

The temporal model now records rolled-back acquisition generations separately
from live/closed/destroyed successful imports. It checks each failure frontier's
return codes and rollback identities and consumes the precise failed owner's
cleanup report. The stricter existing `AcquisitionModel` and ABI/checkpoint joins
are unchanged from the first generation-aware family. Native frame replays must
reject a missed fault return, missing rollback return, and rollback free relabelled
to the live replacement. Map-failure cleanup attributed to the survivor is rejected
by the temporal owner-report checker; the ABI observer alone does not claim to
validate Python cleanup-report ownership. These controls are observation mutations,
not newly injected native mutants. Existing real native controls remain mandatory.

`history_selftest.py` and worker `test_comm_resource_history_recovery.py` execute
failed-generation/recovery positive histories and asserted rejection controls,
including wrong exception and missing owner diagnostic. They run without new
runtime dependencies. Full native/recovery frames and matched normalized traces
are retained in `.build/evidence.jsonl` as `history-native-complete`, with the
operation, close order and rolled-back generation recorded. The corresponding
`history-recovery-relation-complete` and
`history-recovery-synthetic-rejections` records distinguish actual compiled-binding
histories from synthetic replay challenges. Failures stay visible under the same
report name. Implementation, local assertions and public smoke are not independent
semantic review; this extension remains **UNREVIEWED**.

## Controller prefix failure atomicity

This family preserves the exact e000024 native/protocol/history regression corpus
(artifact `f48fcaf5b843d3c4`) and its reporting registry. Only the uninjected
controller ownership/unwind code, supplementary controller tests and this
explanation change. No new report names, native variants, dependencies, product
seams, device evidence or independent authentication are introduced.

`Peer` registers the first checkpoint pipe before acquiring the next pipe and
registers the tap pipe before setting its mode. Closing a parent copy removes
that individual descriptor from ownership immediately; a later exception cannot
leave an already closed copy in a stale batch. Teardown transfers registered
resources to a local stdlib ExitStack before process work. Child termination and
bounded reaping precede transcript publication. Stream/pipe closure and parent
isolation checks are independent callbacks, so a publication or earlier cleanup
exception cannot skip the remaining releases. Diagnostic exceptions stay visible;
Python exception chaining retains the original controller-body failure rather
than silently converting interruption into success.

`controller_selftest.py` runs real kernel faults in dedicated uninjected exec
sandboxes. After warming tempfile state, it lowers only its own soft
RLIMIT_NOFILE, keeps the hard limit intact, fills a bounded set of `/dev/null`
descriptors, and frees calibrated slots. The exact constructor source line and
EMFILE must identify first checkpoint pipe, second checkpoint pipe, tap pipe, or
subprocess start. Limits and fillers are restored in finally before inventory or
recovery. The entire descriptor identity inventory, unrelated retained caller
FD, backing payloads, environment, loader namespace and owned-child inventory
must match their baselines while that sandbox is still alive. No shell/global
limit changes, system-wide exhaustion, sleeps or finalizer-based cleanup count.

The diagnostic test keeps an owned child live, then points the candidate's sink
at its own temporary directory and raises a deliberate body exception. The
reached transcript write must raise EISDIR with that body exception retained in
its context chain. Pipes and streams must be closed, the child must be reaped,
and caller resources/environment must survive. The interrupted-report parser
rejection is also asserted; this is a candidate-authored protocol check, not an
independent reporting gate. Restoring the sink and limits is followed by recovery
in the same controller process, without resetting controller or native state.

Under `parent_isolation`, every fault is followed by a real compiled-binding
peer import, native copy/readback, external bytes, retained-handle explicit
close/repeat-close/destruction, FD reconciliation and normal peer exit. The
pre-existing repeated native matrices still run. Worker
`test_comm_controller_failure_atomicity.py` separately executes controller-only
sandboxes; their recovery subprocess is explicitly labelled controller-only and
cannot substitute for compiled-binding evidence. The diagnostic controller-only
child likewise exercises Python teardown, not a fake native binding.

Reproduce focused controller-only tests with:

```
python3 tests/vmm_stub/controller_selftest.py --cut 3
python3 tests/vmm_stub/controller_selftest.py --cut diagnostic
.venv/bin/python tests/vmm_stub/controller_selftest.py --cut 3 --native
.venv/bin/python tests/vmm_stub/controller_selftest.py --cut diagnostic --native
.venv/bin/python -m pytest tests/ut/py/test_worker/test_comm_controller_failure_atomicity.py -q
```

`controller-fault-complete` and `controller-sandbox` records append to the same
`.build/evidence.jsonl`, including reached fault stage, pre-exit inventory,
recovery class, live native identity and recovery PID. The round-r010 handoff
preserves an exact-archive old/repaired comparison: the old constructor leaks at
the second pipe cut and old diagnostic failure bypasses closure. A per-descriptor
ExitStack acquisition comparator passes the same controller-only relation but
adds ownership/transfer machinery with no demonstrated stronger relation; it is
not scheduled as a reporting-tie retry. These are candidate-controlled review
observations, not ledger performance measurements, independent review, or an
explanation of an undisclosed historical confirmation outcome. Semantic review
remains **UNREVIEWED**. Public smoke execution status is recorded separately in
the implementation handoff; the implementation alone does not assert it ran.

## Partial transcript publication rollback

This version retains the e000025 controller construction/unwind repair and every
native/protocol/history assertion and report name. The original EISDIR trial is
already covered there. A distinct real-kernel controller-only execution reaches
EFBIG during a buffered transcript append with nonzero file-size headroom: child
reaping and FD cleanup succeed, but a truncated JSON record remains after the
previously committed prefix. Later successful appends then cannot be decoded as
JSONL. This is a diagnostic integrity defect, not a native lifetime defect or a
report-count deficit.

`record` now encodes before opening, takes an exclusive advisory `flock` on the
candidate-owned file, remembers its committed size and completes unbuffered
writes explicitly. A raised append rolls the file back to that size before the
error propagates. All candidate writers use this same protocol, so one writer
cannot truncate another writer's committed record. Closing the descriptor
releases the lock on success or failure. Teardown still reaps the child before
publication and closes every registered resource even when publication fails.
The body failure remains in the diagnostic exception's context chain.

The new `diagnostic-partial` sandbox keeps a peer live, uses a candidate-owned
regular diagnostic file with a literal valid prefix, lowers only its own soft
RLIMIT_FSIZE and temporarily ignores SIGXFSZ. The native peer is started before
that limit changes. The hard limit is never lowered. A deliberate body failure
must trigger EFBIG from `record` while appending its transcript. Finally restores
the limit, signal disposition and sink. Before recovery, the exact original file
prefix, controller FD identities, retained caller resources, environment, loader
namespace and owned-child inventory must be intact. The interrupted report is
rejected. Recovery then appends to the same restored diagnostic file in the same
controller process; every line must decode, and native mode requires a successful
normal peer transcript after actual import/copy/explicit-close recovery. The
existing `parent_isolation` runs this relation along with all earlier fault cuts;
worker pytest executes the explicitly labelled controller-only variant.

Focused reproduction:

```
python3 tests/vmm_stub/controller_selftest.py --cut diagnostic-partial
.venv/bin/python tests/vmm_stub/controller_selftest.py --cut diagnostic-partial --native
.venv/bin/python -m pytest tests/ut/py/test_worker/test_comm_controller_failure_atomicity.py -q
```

`controller-fault-complete` records distinguish `diagnostic-EFBIG` from the retained
EMFILE/EISDIR trials and include reached stage, limit/signal restoration, rollback,
JSONL recovery and recovery class. `controller-publication-recovery-evidence`
retains the successfully parsed recovery file's complete records before scratch
teardown, including native calls, copies, checkpoints and the final transcript.
The round handoff preserves the exact e000025
old-writer counterexecution and revised execution. These tests are executed
candidate-controlled review evidence, not independently authenticated semantics.
This rollback covers synchronous exceptions on the local regular file; it does
not promise crash/power-loss durability, recovery from failed truncation, atomic
visibility to unlocked streaming readers or protection from noncooperating
writers. Such failures remain visible exceptions. No fsync/durability, exhaustive
fault coverage, new top-level PASS record or numerical gain is claimed. Semantic
review remains **UNREVIEWED**; final public smoke status belongs to the handoff.

## Reproduction and limits

```
bash tests/vmm_stub/build_stub.sh
bash tests/vmm_stub/run.sh
.venv/bin/python -m pytest tests/ut/py/test_worker/test_comm_resource_history_equivalence.py tests/ut/py/test_worker/test_comm_resource_history_recovery.py tests/ut/py/test_worker/test_comm_native_output_attribution.py tests/ut/py/test_worker/test_comm_native_output_token_lifetime.py tests/ut/py/test_worker/test_comm_kernel_lifetime_relay.py tests/ut/py/test_worker/test_comm_kernel_vma_conservation.py -q
```

The known raw evidence file is `tests/vmm_stub/.build/evidence.jsonl`: every
command/response, kernel inventory/target, child stderr/exit and external byte
hash is retained, including baseline and mutant failures. Preserve it before
public teardown removes tests/vmm_stub. Individual unreported functions can be
called by importing driver with that directory on sys.path; no mutant emits
contract records. All variants are built together, so reproduction uses the same
artifacts and predicates, not alternate product builds.

Implementation and execution are distinct from separate semantic review. This
candidate supplies reviewable, candidate-authored assertions and raw observations;
it supplies no independent review service. The frozen verifier authenticates only
its documented process gates and parsed reporting, not ownership or lifetime
semantics, registry uniqueness, mutation adequacy, or actual native-path coverage.
Host memfds model Linux reference and mapping semantics only. No hardware/device,
sealed confirmation, performance or autonomous-hardness claim is made. Existing
fixtures and frozen exclusions are unchanged. These tests do not explain the
undisclosed original e000004 or e000017 confirmation disposition. Mapping
conservation is scoped to observed native reservation intervals and controller
backing identities, not every unrelated allocation in the process. No RSS,
process-wide VMA-count, global memory-leak or real ACL ownership claim is made.

## r011 spatial-copy frame conformance

This integration preserves exact latest repaired baseline e000026, artifact
`359a6f28a25e7e92`, and its unchanged reporting registry. Spatial checks run
inside existing `shared_backing_visibility` and `oracle_negative_controls`.
The controller prefix/publication repairs and generation-aware native histories
remain unchanged. No reporting increment is attributed to the spatial work.

Pinned `RegionMapping::validate_mapping_range_or_throw`, `copy_to` and `copy_from`
permit positive in-range subintervals. New agent commands use actual compiled
`_host_vmm_copy_to` / `_host_vmm_copy_from` on onboard imports. The tap joins
acquired base plus requested offset, exact count/capacity, direction and live
generation. Legacy full-buffer predicates remain intact. Native, FD and VMA
observers remain active for normal and both new control libraries.

`spatial_copy.py` checks controller-owned reference bytes after each operation:
partition equivalence to a full transfer, reversed-disjoint-write commutation,
and overlapping sequential last-write-wins composition. Witnesses include an
interior interval, a page crossing and the final valid byte. External pread
must match requested bytes and preserve the complete complement. Native alias
reads, distinct backing and sentinel isolation remain checked. Independently
allocated host buffers have both guards checked; reads match the source slice
and preserve backing, while writes preserve their source and guards. Byte/frame
discrimination is credited only after normal explicit close, repeated close,
destruction, owner diagnostics, descriptor reconciliation and full native-history
validation. Crashes, trace-schema failures or cleanup failures are not kills.

Same-source `short_partial` copies one fewer byte on partial H2D writes but
returns success. `overwide_partial` copies the requested bytes and flips one
adjacent byte proven inside the same mapped extent; at the last valid byte it
uses the preceding byte. Neither reads past the allocated host buffer. They do
not activate on warmup or complete-buffer transfers. Both retain the permanent
grant abort, full export checks and typed direct-tripwire tests. All variants
and inherited replay trees are compiled inside `build_stub.sh`.

`test_comm_spatial_copy_framing.py` runs the complete exact inherited workload
against each mutation before crediting spatial discrimination. Four archived
sources in `inherited/` are byte-exact from e000026 and hash-checked; all other
replay helpers match the preserved baseline. Isolated `.build/inherited_*`
trees use a mutated normal library without changing product code. Tests require
the literal complete report registry, normal exit, final repeated matrix and
actual native complete-buffer-copy records. Assertion-bearing self-tests also
accept legal subrange traces and reject wrong address/count/capacity/direction,
invalid ranges, incorrect requested bytes and altered guards/complement.

Reproduce with the standard build, configured pytest suite and runner through
the public devkit. Main raw frames/maps/FDs/bytes are in `.build/evidence.jsonl`;
complete inherited-mutant traces are in
`.build/inherited_short/.build/evidence.jsonl` and
`.build/inherited_overwide/.build/evidence.jsonl`. Pytest publishes archive
hashes and survival summaries to the main stream. Retain all streams before
teardown; public development copies are under `runs/r011/wave1/implement/`.
These are unledgered development evidence, not formal timing or confirmation.

All semantic assertions are candidate-controlled and remain UNREVIEWED. Neither
the reporting floor nor these tests independently authenticate semantics or
establish a hard research frontier. No real device/ACL ownership, concurrent-copy
linearizability, arbitrary crash consistency or independent reviewer is claimed.
Qualified closure or separately authorized evaluator revision is an unblocking
operator handoff, not an execution or success prerequisite.

## r012 native lease causal-cut bracketing

This family starts from the exact e000032 source tree (reference patch SHA-256
`ef28263004722804acb20ab964be58c96dfede4836cff61cb8eb6827fd18d479`).
The prior family is unchanged. This optional extension preserves every existing
report and does not claim a numerical gain, product defect or new independent
acceptance gate. All inherited rollback, generation, attribution, spatial,
controller-publication and actual native negative controls remain enabled.

`temporal_gate.c` is a separately built child-local interposer in front of the
normal test library. The uninjected controller creates backing files, a native
trace file and gate acknowledgement/release pipes. The interposer matches an
explicitly armed operation identity, target address, host pointer, count,
capacity and direction. It parks either before the real successful ACL transfer
or after transfer but before ACL return. Warmup and ordinary gate-disabled
copies remain unchanged. The permanent grant abort and resolver surface are
still provided by the normal library. Loader provenance checks join all tapped
symbols and their RTLD_NEXT delegates to the two built libraries.

`temporal_child.py` uses ordinary compiled onboard import, copy and close APIs,
not sim mappings or delayed-copy product helpers. After actual ACL entry, its
main thread observes the source `_region_closing_for_test` state and positive
`_region_active_leases`, rejects a new target lease with the exact source error,
and completes a distinct sibling's native write/read while the target is parked.
The controller independently reconciles the imported duplicates, exact native
returned mapping/physical/token identities, live VMAs and backing bytes. Host
buffers and RegionHandle owners remain live until all workers join. Pre-transfer
and post-transfer observations have direction-specific backing and host-byte
expectations; guards and the complete byte complement remain checked.

The temporal observer is deliberately separate from the serial command epoch
model. Its composite epoch is stable, thread-local operation tags identify copy,
close, acquisition and sibling calls, and sequence allocation/emission is locked
without retaining an observer lock over a delegate or gate. Resource-mutating
operations are not scheduled concurrently in the stub: while a target is parked,
close is draining its native lease and the sibling copies finish before release.
The observer records native copy return before the source-correct target
Unmap/Release/Free sequence, not Python thread-return order. Both workers must
finish without lost exceptions; repeated close/destruction must add no cleanup,
owner diagnostics must be empty and live kernel observations must show no
remaining imported duplicate or target/sibling reservation after native close.

`close_clean` includes both pre-transfer directions. `shared_backing_visibility`
includes gate-disabled controls and both post-transfer directions.
`oracle_negative_controls` includes deliberately bypassed native gates, which
must complete native copy/cleanup normally and then fail only the missing-entry
predicate. This demonstrates overlap discrimination, not a native lease bug.
Synthetic assertion counterhistories reject missing entry/CLOSING, premature
completion, wrong identity, early teardown, lost worker error and missing
release acknowledgement. They are classified as synthetic, not product races.
The new `test_comm_causal_onboard_close.py` exercises the actual complete temporal
matrix plus countercontrols and malformed/duplicate/wrong-epoch trace checks.
No report labels or fixture exclusions are added.

Reproduce using the normal build/pytest/runner via the public devkit, or import
`temporal_copy` in a fresh uninjected controller and invoke `trial('pre', 'to')`,
`trial('post', 'from')`, `clean_trials()` and `negative_trials()`. All gate code
is compiled inside the timed build stage. Polling observes actual native state;
deadlines bound failure and never establish overlap by elapsed time. Every child,
pipe and temporary diagnostic file has bounded controller cleanup. The gate's
watchdog terminates incomplete execution rather than reporting synthetic PASS.
Raw `temporal-transcript` and `temporal-native-complete` observations, including
native traces, process status, kernel maps/FDs and host/backing bytes, append to
`.build/evidence.jsonl`. Preserve the known file before public teardown. These
remain candidate-controlled development/review assertions, not authenticated
semantic coverage, general linearizability, arbitrary cancellation safety,
hardware ACL ownership or sealed confirmation evidence.

## r013 native rejected-copy noninterference

`native_copy_rejection_noninterference_v2` preserves the later temporal
integration associated with e000033/e000034 and versions the unfinished family
rejected by decision e000037. The dedicated source-invalid workload is not a
relabelling of the delivered spatial or temporal checks. The inherited spatial
agent still rejects invalid intervals in Python; its valid-slice contract is
unchanged. The new report `native_copy_rejection_noninterference` owns the
complete native exception, noninterference, recovery and sentry-control relation.
It does not split boundary examples into separate reports.

Pinned `python/bindings/task_interface.cpp:550` rejects empty copies, offsets
beyond the mapping, and counts exceeding the remaining extent with
`std::out_of_range("mapped-region byte access is out of range")`. Validation
precedes device binding, address arithmetic and ACL copy dispatch. The compiled
`_host_vmm_copy_to` and `_host_vmm_copy_from` bindings acquire a RegionLease
before that validation, after their separate nonzero-host-pointer check. The
expected Python exception is exactly IndexError with that native range message.
Null pointers, argument-conversion failures and CLOSING admission failures do
not satisfy this regression.

`rejection_child.py` imports actual onboard target and distinct-backing sibling
mappings, retaining their RegionHandle owners through explicit close. It uses
fixed allocated host storage, a nonzero interior pointer and representable
unsigned native arguments. There is no Python range check before the compiled
call and no buffer allocation based on a requested count. A separately compiled
`copy_sentry.c` interposer precedes the ABI tap and normal test library through
child-only LD_PRELOAD. When armed it aborts at every ACL memcpy entry, before
transfer, with `VMM_COPY_ENTRY_SENTRY_64b7560b1` and exact PID, entry count,
direction, capacity and count. The normal library's MemSetAccess abort is still
unconditional, including during recovery and sentry controls. Build compiles
this interposer along with all inherited libraries inside build_stub.sh.

Matched fresh children submit legal final-boundary copies in both directions
with the sentry armed before invalid trials start. They must abort specifically
with SIGABRT, exact sentry diagnostic, unchanged backing and no completed copy
acknowledgement. `dladdr` and file hashes attribute the interposer, tap, normal
delegate and compiled extension. The dedicated child explicitly disables Python
faulthandler's optional crash traceback; any nonempty PYTHONFAULTHANDLER value,
even "0", otherwise enables it at interpreter startup. Native abort status and
the exact dedicated diagnostic remain mandatory. The worker regression starts
with PYTHONFAULTHANDLER=1 to exercise this observer repair, not a weaker signal
predicate. Unrelated crashes, grant trips and loader errors cannot satisfy it.

The minimal basis reaches each source predicate in both directions. The
interleaved basis also checks at-end and unsigned-maximum requests, with fixed
host storage and the validated entry sentry armed. A completed acknowledged
invocation records callable, native path, handle/generation, offset/count,
pointer and full host bytes. Each exact native exception must leave the sentry
entry count and ABI trace unchanged, release all temporary leases, preserve
complete controller-owned backing and host bytes, retain FD/native identities
and live mapping extents, and leave owner cleanup diagnostics empty. An empty
trace alone is not a no-dispatch witness.

Disarming only the copy sentry permits valid native near-boundary write/read
recovery on that same owner and progress on the distinct live sibling. External
pread and guarded host bytes must match a controller-owned reference, including
backing complements and sentinel isolation. Recovery is interleaved after each
rejection in the stronger basis and after each direction in the minimal basis.
Both close orders require exact native Unmap/Release/Free attribution, repeated
close/destruction without extra cleanup, release of only imported duplicates,
no remaining mapped intervals and unchanged caller descriptors. No native state
reset or sim-region substitute is used.

A real disarmed legal request supplied to the rejection expectation must fail
specifically for its missing native range exception, after ordinary native
dispatch, not for a loader failure or an inactive sentry. Executed synthetic
assertion tests separately reject missing/wrong invocation or exception, copy
entry/events, changed host/backing/FD observations and a retained lease. These
are candidate-authored assertion tests, not product mutants. No product range
guard is changed, so product mutation adequacy is not claimed.

The composite executor runs within the existing repeated isolation matrices;
only main emits its unique report. The literal worker registry includes it and
continues to reject missing, duplicate, unknown, malformed and interrupted
reports. The exact inherited mutant-replay registry remains unchanged, with its
archived sources still hash-checked. Existing tests and exclusions are preserved.

Focused reproduction after the standard build:

```
.venv/bin/python -m pytest tests/ut/py/test_worker/test_comm_native_copy_rejection.py -q
.venv/bin/python -c 'import sys; sys.path.insert(0, "tests/vmm_stub"); from rejection_copy import run; run()'
```

Raw `rejection-native-complete`, `rejection-same-owner-recovery`,
`rejection-sentry-control`, `rejection-cleanup-complete`,
`rejection-transcript` and `rejection-matrix-complete` records append to
`.build/evidence.jsonl`; the final marker is written only after all positive
and intended-cause controls finish. Public development captures and exact patch
hashes are preserved under `runs/r013/wave2/implement/`. The first serialized
feasibility smoke completed the new unreported workload through pytest and all
inherited reports; the final integrated submission is smoked separately.
The source-disappearance errors in wave one's inherited replay are not diagnosed
as a product defect or silently patched; serialized wave-two validation must
reexecute those unchanged assertions successfully.

This is genuinely executed candidate-controlled maintenance evidence, not an
independently authenticated semantic requirement, a discovered product bug,
sealed confirmation or performance measurement. Numerical reporting acceptance
does not resolve the c5 research-admission blocker. Semantic review remains
UNREVIEWED. The retained champion e000032 and later integration e000033/e000034
remain distinct historical artifacts.

## r015 predicate-separated copy-error completion

`predicate_separated_copy_error_completion` preserves the complete accepted
integration from e000038 and reconciles the unvalidated r014 error-completion
draft. The existing native success-only temporal and rejected-copy observers are
unchanged. There is one composite `native_copy_error_completion` report, emitted
only after the actual native positive/negative matrix and assertion challenges
complete, never a report per direction/effect/control.

### Source, intent and native attribution

`error_gate.c` compiles inside `build_stub.sh`, with the normal delegate retaining
its unconditional aborting grant tripwire. `error_child.py` imports actual
`_task_interface` compiled bindings and real onboard target/sibling owners under
child-only preload. Nonzero valid ranges, guarded allocations and the unchanged
pinned ABI are used; no native-entry monkeypatch or product change is present.
The source-derived RuntimeError is exactly `aclrtMemcpy H2D failed with code 731`
or its D2H counterpart. These are deliberate pretransfer/posttransfer test-stub
effect models, not real ACL error atomicity or product-defect claims.

Before launch the uninjected controller freezes a `TrialIntent` and records it
separately from injector configuration, full seed hashes and exact loaded-library
hashes. After import, native owner generation, target address and host pointer
are joined to entry/selection/return events, count/capacity, direction, process,
thread, delegation result and loaded-symbol provenance. Semantic predicates take
the immutable controller record explicitly, not a label returned by the child.
Changing diagnostic control/effect/schedule labels alone cannot change a verdict;
a saved-observation self-test exercises that property.

The prerequisite chain checks provenance, dispatch identity, configured effect,
full external backing and complements, guarded host bytes, independent sibling
resources/FDs/VMAs, acknowledged native ordering, worker completion and exact
cleanup before the expected exception/reached-fault concern. Injection construction
and observation are separate. Controls still have explicit predeclared contrasts:
a masked error exposes native success but must fail the expected exception;
a missed selector completes the valid native neighbor but must fail fault reach.
No generic crash or incidental earlier failure qualifies either control.

### OPEN recovery and CLOSING cuts

In both directions and for both effects, OPEN trials capture the complete
error-effect checkpoint and zero active leases before disabling only the selector.
Immediate same-owner and distinct-token sibling recovery tags its own native
operations, without reset/reimport or erasing the earlier effect checkpoint.
Recovery source and destination have independent allocations/pointers, retained
through completion; destination bytes initially complement every expected payload
byte. The observer checks both source and destination guards, full backing,
unchanged complements and identities. An actual native interposer control omits
only the target's recovery D2H transfer while returning success. After normal
native dispatch/recovery/cleanup/exit, this must fail specifically
`copy-error-recovery-host`; preserving already-correct bytes cannot pass it.
This is a test-interposer contrast, not product mutation adequacy.

CLOSING trials park the selected ACL call after its chosen effect but before
return, observe native CLOSING with its active lease and retained resources,
reject new target admission and complete sibling work before controller release.
Only the acknowledged release permits error completion, lease unwinding and
source-correct teardown. Ordering is native event ordering, not Python return
ordering. Explicit close, repeated close and destruction must not duplicate
releases, leak imported FDs/VMAs or produce unrelated owner diagnostics.

Clean matched programs run in both OPEN and CLOSING schedules, for each direction
and cut. A pretransfer parked clean call completes its transfer after release;
a pretransfer error does not. Their final byte expectations deliberately differ.
Posttransfer clean/error programs share their selected effect. Reached masking
controls preserve error effects and must complete cleanup/normal child exit before
being rejected only for the missing expected native exception. Missed selectors
must be rejected only as unreached. Synthetic identity/error/order/effect/lease/FD
and cleanup mutations supplement, never replace, these native contrasts.

### Evidence and reproduction

The literal worker registry remains separate from the driver's registry. Existing
fixtures/assertions and the frozen exclusion are preserved. The worker test runs
the complete new matrix in an uninjected controller and checks environment, FD
and loader isolation. After the full build:

```
.venv/bin/python -m pytest tests/ut/py/test_worker/test_comm_native_copy_error_completion.py -q
.venv/bin/python -c 'import sys; sys.path.insert(0, "tests/vmm_stub"); from error_copy import run; run()'
```

`.build/evidence.jsonl` holds `copy-error-intent`, raw child stdout/stderr/status
in `copy-error-transcript`, complete native observations in
`copy-error-native-complete`, prerequisite/verdict records, intended-cause
`expected-rejection` records and final `copy-error-matrix-complete`. The final
marker requires positives, parked clean neighbors, masking/missed selectors,
omitted recovery reads and assertion tests. `run.sh` reconciles the current draft
runner rather than its archived direct-exec version: it captures exact
`.build/runner.stdout`, `.build/runner.stderr` and `.build/runner.status`, replays
both streams unchanged and propagates nonzero status. Missing observations,
interruption and cleanup failures cannot be fabricated as PASS.

Preserve the known evidence file and runner streams before public teardown.
The exact submitted patch hash, chosen source reconciliation, dependency/build/
self-test/precheck readiness, public smoke streams and status are recorded in
`runs/r015/wave1/implement/` outside the patch. An implementation or static
precheck is not native execution; inspect those development records before
claiming execution. Candidate-owned evidence is not independently authenticated
semantic acceptance, sealed confirmation, hardware evidence or hard research
admission. Numerical report cardinality alone cannot establish assertion adequacy.

## r015 wave-two report-publication repair

`predicate_separated_copy_error_completion_v2` retains every native implementation,
observer, assertion, control and report from the ledger-backed wave-one family.
Wave one's formal decision failed while checking the built library (e000041).
Its saved public smoke and decision used the same mutable remote checkout during
an overlapping interval; this is a readiness discrepancy, not evidence of a C
source defect or a product failure. Wave two requires serialized smoke completion
and teardown before handing the patch to the formal decision runner. It does not
change the verifier, shared checkout policy or product code to hide that failure.

The runner now checks the captured completed report with `validate_report` after
replaying raw stdout/stderr. A zero driver status with an empty, partial,
duplicate, unknown or malformed registry is an interrupted report, not successful
completion. Completed semantic FAIL records still pass report-shape validation,
remain visible unchanged and retain their existing zero exit behavior; they are
never converted to PASS. A nonzero driver exit propagates exactly, even when its
partial output happens to contain PASS records. `.build/runner.status` records
the actual driver status, so report-validation failure is distinguishable from a
driver exception. Publication validation prints only an error diagnostic on
failure and never synthesizes contract records.

The worker runner regression executes the actual shell script and protocol module
with isolated synthetic child programs for completed success, semantic failure,
missing/partial/duplicate/unknown/malformed output and nonzero interruption. It
checks exact stream replay, saved streams and saved driver status. These are
runner-boundary assertion tests, not native semantic evidence or added contract
reports. The complete native matrix must still execute through the public smoke.
Development patch identity, source-preservation audit, serialized smoke result,
raw native evidence, stream capture and teardown readiness are saved outside the
patch under `runs/r015/wave2/implement/`. Those candidate-owned records are not
ledger measurements, sealed confirmation or independent semantic authentication.

