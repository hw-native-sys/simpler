# PR hardware test commands

On an open PR targeting this repository's `main`, post one command:

| Command | Hardware tests | Aggregate check |
| ------- | -------------- | --------------- |
| `/run a3-network1` or `/run-a3-network1` | Daily's A3 two-machine Network1 suite | `ci/run/a3-network1` |

A5 UT and onboard scene tests run in automatic PR CI on affected changes.
The A5 comment command is disabled.

Surrounding whitespace is accepted. Only maintainers and admins can
admit hardware work. The optional `recover <request-id>` suffix targets one
pending request. Edited comments and unrecognized arguments do not admit tests. A substring prefilter may start the small hosted router when
someone quotes an alias; the Python controller checks the complete command
before any dispatch or status write.

## Execution and feedback

The controller follows PyPTO's `/ci full` protocol:

1. `ci-command.yml` validates permission, the PR head and GitHub's test merge.
   It pins the head, base and test merge before queueing. If any of them changes
   before dispatch, post a new command for the new snapshot. If GitHub keeps returning
   an older test merge, the rejection identifies its parents and the expected base and head.
   Update the PR branch with the latest main and post the command again.
2. It writes a pending request marker on the admitted head before dispatching
   the selected workflow from trusted `main`, then binds the returned run ID before
   releasing the queue. A failed pending write prevents dispatch.
   If GitHub rejects the dispatch, the request's check reports failure and links
   to the command logs. If the response is lost, the controller looks up that
   request and leaves its marker available for reconciliation.
3. The Network1 workflow verifies the dispatch and pinned merge, then calls
   `_st-network1.yml` with platform `a2a3` on the Daily runner pool. Its result
   requires the two-machine suite to pass.
4. `ci-command-status.yml` publishes the selected command’s aggregate check.
   `ci-command-progress.yml` directly mirrors suite progress under
   `ci/run/<command> / <suite>` with job-log links. Skipped and neutral suites report an error with the original conclusion.
   Both checks are optional for merging.

Progress appears in PR Checks. Command validation/dispatch failures receive a
comment with the reason and command-log link. There is no separate running
comment to maintain. Head, base and tested merge are recorded in the source
run's summary; its title identifies the PR, head, base and request attempt.

Repeated commands reuse an already running or passing run for the same PR
head and current base. A successful finalizer can be reused while its check is still pending.
A repeated comment with an unbound request looks up the original request ID before requesting hardware.
If GitHub has not indexed the run, an ordinary comment keeps its request pending.
If the original command has finished and no run can be found, copy the recovery command
from the failure message, for example `/run a3-network1 recover 900-1`.
It applies only to that pending request on the same PR, head and base.
If an accepted run appears late, only the run with a recorded binding may start hardware.
If main advances, the next command tests the new merge
even while an earlier run is in progress. A failed run can be requested again. Native failed-job
reruns preserve earlier successful dependencies. Re-running comment admission
is rejected; post a new comment to admit another revision. A full native test
rerun rechecks the original pinned inputs; it cannot silently move to another
head. Hardware jobs for the same PR and suite queue across revisions and reruns.
Retrying an older run leaves newer tests running.

## Ownership and recovery

Command admission, hardware preparation and aggregate publication use the same short writer queue.
Progress has a separate queue, so a long monitor cannot block admission or
final aggregate publication. The queue keys use command plus head SHA because
commit statuses are shared by every PR pointing to that commit. The latest
admitted request owns the shared statuses; each run retains its own tested
merge and logs.

A pending marker and its bound run/attempt protect against an older publisher,
including when run searches lag or the final aggregate write fails. Publishers
verify source workflow, repository, default branch and run identity. They read
Actions job metadata rather than PR files, comments or artifacts. Status URLs
and request markers locate the owner; verified workflow metadata establishes
its identity. A manual run must pass the authorization step before taking over
the aggregate or suite statuses. If metadata lookup fails, only a run with
a matching status binding can report a failure. Otherwise the current status
is preserved for reconciliation.

Each suite records its source workflow, run number and attempt. The current aggregate owner
can replace an older result even after its source run is deleted, using the recorded workflow
sequence or a suite status that predates the current run. If ownership or order is uncertain,
the monitor preserves the suite while it checks the source.

Progress rereads persisted statuses after API failures, including a write whose
response was lost. It retries five times with exponential backoff, shares a
500-request/hour polling budget, reserves 200 API requests for aggregate writers,
and waits for quota reset when capacity is insufficient. The watch window is
five hours; an `always()` notification requests final aggregate reconciliation
on exit. Metadata pagination fails closed at its documented API bounds.

To recover without running hardware tests again, manually dispatch
**CI Command Status** on `main` with the command and its existing `run_id`. Dispatch
**CI Command Progress** with the same inputs to resume suite visibility for the current attempt. The
finalizer explicitly notifies both workflows because `GITHUB_TOKEN` dispatches
may not emit downstream `workflow_run` events reliably.

## Source and adaptation

The Python helpers and command/status/progress workflow structure are adapted
from [PyPTO commit c84b5866](https://github.com/hw-native-sys/pypto/tree/c84b5866b7cbc11b8bdfd35a15f7368a8a3f1f3d/.github).
The shared API, ownership, rerun reconstruction, routing, publication and polling
contracts retain that implementation and its regression tests. A5 adaptations
are its maintain/admin permission policy, workflow/job names, pinned test merge,
status labels and the commit-wide ownership key. PyPTO's lint prerequisite and
branch-distance gate are not A5 policy.

`.github/ci-commands.json` supplies aliases, workflow names, required suites and
status labels. A new command adds its profile and workflow calls while sharing
`ci_control.py` and `ci_progress.py`; its admission policy must be explicit.
Control jobs check out helpers from `github.workflow_sha`, and hardware jobs
receive read-only credentials and only the validated merge checkout.

The workflows and their helpers must exist on `main` before comment
commands can use this protocol. Local mocked-API tests validate control logic;
end-to-end delivery and hosted token permissions still need validation after
deployment.
