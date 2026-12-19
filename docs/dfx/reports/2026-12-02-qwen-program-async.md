# Qwen Program async: main and PR #3369

The A3 Qwen3-14B Program test still serializes L2 Native Prepare on the
measured main revision, including the pending-frame check from
[PR #3380](https://github.com/hw-native-sys/simpler/pull/3380).
Adding [PR #3369](https://github.com/hw-native-sys/simpler/pull/3369) allows
most successor preparation and enqueue to happen during predecessor execution.
HBG device handoffs improve substantially. **TMR still needs optimization:**
its preparation overlaps, but its device boundary gap increases and this
capture's TPOT does not improve.

These are observations from the pinned revisions below. Each configuration has
one warmup cohort and one measured cohort, with Host tracing enabled. They
establish the observed pipeline behavior, rather than a repeated clean
performance acceptance result.

## Workload and provenance

| Item | Value |
| ---- | ----- |
| Measured main | `1654604c26cdd00b0f363c41f3dd46da857dd6d2` |
| PR #3369 head | `19eb6cc9f3f0f87b1db788120ac7b65cee2e9099` |
| Test merge of those two parents | `d764920aaff419b5b427208a651a76078476f045` |
| PTO-ISA pin, both arms | `01439aa71c1affc1751d60efa55324978bcfc533` |
| Model | Qwen3-14B BF16, 40 layers |
| Requests | B16, 3338 input tokens, 128 output tokens |
| KV | 512 pages, 128 tokens per page |
| Scheduling | `async=true`, `max_in_flight=2` |
| Placement | Same A3 device 0, Host CPU affinity 0-31 |
| Samples per configuration | 127 measured decode runs, 126 adjacent pairs |

Serving and PyPTO dependencies are frozen across the two arms. For each
runtime, both arms use the same model source. Python bindings and Host,
AICPU and AICore runtime artifacts are rebuilt for their corresponding
Simpler revision. Loaded module paths, process mappings and artifact hashes
are checked against the selected build. Model code generation and prebuilt
binary preparation finish before device allocation; model initialization,
weight upload and requests execute inside the allocated device task.

The main Host runtime lacks `simpler_progress_run_observation`. Both candidate
runtimes export that interface, and the matching bridge requires it. The
candidate therefore exercises the complete implementation of PR #3369, rather
than a Python wrapper paired with an older Host runtime.

## Measured results

A completely hidden Prepare means the entire `chip.run.bind` interval lies
inside the predecessor's measured Device execution window, even at the
endpoints of the feasible Host/Device clock placement. The analysis intersects
Host containment constraints from all 127 measured invocations, preserving
same-chip counter spacing. It does not fit an offset to remove gaps.

| Runtime | Revision | Fully hidden Prepare | Strict early enqueue | Prepare median (us) | Device wall gap median (us) | WholeOperator gap median (us) | Diagnostic TPOT (ms) |
| ------- | -------- | -------------------: | -------------------: | ------------------: | --------------------------: | ----------------------------: | -------------------: |
| TMR | main | 0/126 | 0/126 | 26.3 | 790.4 | 695.5 | 37.2085 |
| TMR | main + #3369 | 125/126 | 125/126 | 6512.8 | 1563.9 | 1492.0 | 37.7954 |
| HBG | main | 0/126 | 0/126 | 417.0 | 1350.4 | 979.0 | 38.0214 |
| HBG | main + #3369 | 123/126 | 123/126 | 465.9 | 91.9 | 7.0 | 36.7100 |

Strict early enqueue requires a successful `chip.run.joined_launch` record
with `observed=1`, `unfired=1` and `rc=0`: successor native enqueue has
completed while the identified predecessor's WholeOperator boundary is
still unfired. Prepare, Stage Inputs and Prepare Execution all overlap
predecessor Device execution on the candidate's successful pairs.

The two gap columns describe different boundaries:

- **Device wall gap:** successor `dev_start_cycle` minus predecessor
  `dev_end_cycle`, converted with `dev_cnt_hz` from the same chip counter.
- **WholeOperator gap:** successor `aic_start` minus predecessor `wo_end`,
  using the recorded event timestamps and `ts_hz`. This separately checks
  complete-operator ordering and the handoff interval.

All 126 WholeOperator pairs in every configuration have nonnegative gaps.
Both preheated and measured cohorts pass all 16 requests' complete 128-token
reference checks, finish-reason and usage checks. Each process exits normally,
reports an empty engine shutdown state and leaves the allocated device idle.
The saved Host logs report no drops.

![Three representative runs per configuration](2026-12-02-qwen-program-async/async-comparison.png)

The plot shows three representative runs per configuration. Its statistics
cover the complete measured decode cohort. Candidate preparation for the first
shown run occurs during the preceding run, outside the three displayed Device
intervals. The feasible clock-placement width is retained in each panel.

## TMR follow-up

The next investigation should distinguish the following measured effects.
The capture does not yet establish their root causes.

1. **Device handoff after successful early enqueue.** TMR has 125 strict
   early enqueues and fully hidden preparations, yet its WholeOperator gap
   median is 1492 us, versus 695.5 us on main. Its Device execution median
   changes only from 36265.5 to 36155.6 us. Follow the already-enqueued
   successor through dependency release and actual Device start; treating
   every remaining gap as late Host Prepare would misclassify these pairs.
2. **Prebuilt preparation cost.** TMR bind median grows from 26.3 to
   6512.8 us. In representative run 1523, `chip.run.bind.prebuilt` accounts
   for approximately 6421 us of a 6467 us bind. This work is usually hidden,
   but its allocation, initialization and reuse behavior needs attribution
   before choosing an optimization.
3. **Missed overlap.** Candidate TMR pair 1624 to 1625 does not overlap and
   has a 5133.9 us Device wall gap. Candidate HBG also misses three pairs:
   1607 to 1608, 1647 to 1648 and 1654 to 1655, with gaps of approximately
   5486.8, 3574.9 and 3098.4 us. These exceptions need their own dispatch,
   admission and progress analysis.

For HBG, Device execution median remains approximately 36.46 ms while the
WholeOperator gap median decreases from 979 to 7 us. Its main improvement is
handoff, consistent with the intended pipeline repair. The entire PR is tested
as one candidate; this comparison does not assign the effect to an individual
subchange.

A follow-up should retain exact output validation, bounded observation/error
handling, strict early-enqueue evidence and complete-operator ordering. Repeat
clean measurements in both version orders before claiming a stable TPOT
improvement, while continuing to report missed-overlap pairs.

## Evidence and interpretation

- [All measured pairs and verification results](2026-12-02-qwen-program-async/measurements.json).
- [Main TMR HostTrace](2026-12-02-qwen-program-async/main-tmr.json).
- [Main + #3369 TMR HostTrace](2026-12-02-qwen-program-async/main-pr3369-tmr.json).
- [Main HBG HostTrace](2026-12-02-qwen-program-async/main-hbg.json).
- [Main + #3369 HBG HostTrace](2026-12-02-qwen-program-async/main-pr3369-hbg.json).

Open the HostTrace JSON files in Perfetto. Step/run association comes from
recorded submission identities. Physical Host spans retain their measured
start and duration; chip execution envelopes use the bounded placement described
above. The evidence JSON includes every invocation's bind and runner interval,
chip counter boundaries, all adjacent-pair results, strict enqueue records,
other preparation phases and exact-output verification outcomes. Its
`host_trace_sha256` values identify the published traces.

The existing `assert_native_overlap` helper also requires the successor's
**Host runner** to start after the predecessor's claim release. The candidate's
intentional early enqueue violates that serial-Host-runner assumption. Its
original assertion errors remain in the evidence JSON. Device ordering is
checked separately with the actual WholeOperator timestamps; early Host enqueue
is not interpreted as reordered Device execution.

Archived queue identifiers:

| Task | Result |
| ---- | ------ |
| Architecture probe `task_20261202_013154_15483757066` | completed, exit 0 |
| Main TMR/HBG `task_20261202_013221_157314431043` | completed, exit 0 |
| Candidate TMR/HBG `task_20261202_013950_196964132531` | completed, exit 0 |

The original captures grouped the two runtimes within each version's device
allocation. Future reruns should follow the current repository submission rule:
prepare compilation and inputs outside the allocation, then submit each case
as its own device invocation. Use the pinned model and dependency identities
when reproducing these measurements; a new integration base requires its own
validation.
