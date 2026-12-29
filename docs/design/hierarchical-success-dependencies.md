# Explicit predecessor success

A hierarchical `Worker.submit(..., success_predecessor=handle)` can build and
stage its graph while the predecessor executes. Its activation remains held
until the predecessor's complete result succeeds. Physical END, launch
acceptance, and independent communication storage do not establish that success.
An already finalized successful predecessor adds no hold, including during graph
construction. Any earlier pending FIFO gates still apply. Ordinary independent
submissions do not acquire this dependency implicitly.

The synchronous `completion_callback(error)` extends the predecessor's completion boundary to
an outer runtime's cleanup and output publication. It executes once after
Simpler finalization and before terminal publication or successor authorization.
An earlier error is preserved; a callback failure becomes the result when no
earlier error exists. The callback remains owned through close and cannot close
its own Worker recursively. A `result()` or `wait()` from the callback that
depends on this result fails immediately. This includes an unbounded
`TaskCompletion.wait()` on a Group held by this callback, even after the
Group's builder has returned. Polling and bounded Group waits remain available.
A callback returning an awaitable fails the completion. After a synchronous
graph construction failure, the callback runs after native cleanup and after
the submit lock has been released.
If cancellation or finalization cannot confirm reclamation, the callback receives
`RunReclamationUnconfirmed` with the underlying error as its cause. The caller
retains the run's resources until whole-worker teardown succeeds. The handle's
`result()` and a synchronous graph failure still report their original outcomes.
A failed predecessor cancels unactivated staged
successors; their leases remain live until cancellation is acknowledged.
An onboard staged run's device notifications wait for an explicit GO or CANCEL.
Stream synchronization after that decision retains its configured timeout.
Before any device wait is submitted, a rejected gate binding restores the
original streams and clears the gate arguments after confirmed reclamation.
Finalization does not publish CANCEL for an unsubmitted gate whose initial
upload remains unfenced; its storage stays owned until reclamation is proved.
An unretirable initialization rollback stops device admission and enters the
program context's confirmed-reset close path. A clean rollback keeps ordinary
admission available. Only a confirmed reset retires the gate's device handles;
its Host staging is released separately, without retrying an ambiguous free.
An invalid release decision leaves the gate pending for a valid retry. A failed
collector acknowledgement retains the cancelled run's admission and terminal
bank; retrying the withdrawal does not make them reusable. It also stops device
admission. Close joins the collector readers, confirms device reset, and retires
the gate; a failed reset keeps the owners retained.

Waiting for a successor resolves its predecessor. Waiting for a later
independent run also drives the prerequisites of earlier held FIFO entries.
For example, if B requires A to succeed and C follows B, waiting for C
can finalize A. A failing callback cancels B while C keeps its own result.
Close provides the same progress guarantee in any handle order.
When the FIFO is full and its head needs a success decision, the submitting
thread releases the submission lock and resolves the head's predecessor.
It retries admission before entering the new graph callback. Spare capacity
allows independent submissions without forcing predecessor observation.

An exception stored as the predecessor's
final result cancels its successor, including a callback-raised
`KeyboardInterrupt` or `SystemExit`. An interruption while observing the
predecessor can propagate to the waiter without authorizing the successor.
Close drains the accepted runs before tearing down the native tree. A waiter
that reaches successor resolution after that drain skips the stale run ID.

Native preparation conservatively retains every eligible communication domain,
including contexts passed through scalar arguments. The Python lifetime records
retain those domains before entering the graph callback, independently of the
graph's declared resource uses. A separate backing table includes logically
released domains until physical reclamation. Admission snapshots and physical
release share a lifetime lock; per-task provenance validation never takes it.
Failure may revoke a domain immediately, but physical reclamation waits until
all such native users finish. These lifetime holds do not add execution
conflicts or authorize activation.
Domain release and initialization abort validate rank count and domain rank
against the allocation record before revoking ownership. Invalid arguments can
be corrected and retried; an ambiguous backend reclamation failure cannot.

A held graph callback cannot issue synchronous device allocation or copy
controls. Prepare those resources before submitting a dependent graph.
This includes L4 global-domain reads and writes. An admitted L4 callback
can interleave domain copies with child submissions in the same run.

If B still needs A's success decision and C follows B in the FIFO, a
synchronous device control in C also raises `RuntimeError`. The submitting
thread may have to finish A's completion callback before B can activate.
Observe A's result before submitting C if C needs direct control.
C can still build and submit tasks without synchronous device control.

`Worker.wait_any(handles)` requests native result observation and returns a
selected handle when its outcome is observable. Call `result()` to complete
cleanup and the outer callback. If a child loses contact and Simpler cannot
confirm that execution stopped, `result()` raises for both running and queued
runs. The Worker retains their resources until teardown and rejects new runs.

If every selected run is behind an unresolved success dependency, include
the pending predecessor in the selection. In the example above, wait on
A, B and C together, then resolve the returned handle before refreshing
the selection. Selecting only B and C raises `ValueError`. A callback waiting
for a run held by that same callback raises `RuntimeError`.

A single completion consumer can use
`wake_wait_any()` to refresh its set and `cancel_wait_any()` to stop; both wake
the native condition rather than requiring periodic polling. Worker close
cancels observation waits and drains their operation leases before teardown.

`RunHandle.finalized` reports whether the final result and cleanup outcome have
been published. Unlike `done`, it excludes physical completion awaiting cleanup
or an outer callback. A wait interruption or execution-context refusal may
leave it false; an adapter must keep that run's frame and arguments alive for
another waiter. The query does not consume errors. A true value may represent
failure and does not authorize reuse of quarantined resources.

## Preparation order and resource capacity

Endpoint resource grants bound both ordinary submissions and work
already enqueued behind a device gate. Each occupies a single position
until retirement or confirmed cancellation and drain. GO uses the position
already reserved by the held submission. A sole grant keeps the next run
out of the device queue until the previous run retires.

The final native ACCEPT of an earlier parent can make a held submission
eligible. This transition wakes the scheduler even when the ordinary launch
prefix is unchanged. On the local mailbox path, `enqueue_before_success`
advances from 0 to 1 on the parent grant and to 2 only after the child
successfully submits to the device. The run stays staged until GO or CANCEL.
The entry generation identifies which invocation owns the acknowledgement.

A held FIFO head may prepare after all earlier native runs have retired, even
while its success predecessor's outer callback is pending. The parent publishes
an identity- and generation-bound preparation authorization. This authorizes
preparation only; cancellation and failure take precedence, and activation
still requires the predecessor's complete success. Unauthorised staged calls
retain the existing ordering protection against an earlier dispatch arriving
later through another mailbox frame.

`Worker.run_identity_capacity` is a public read-only directory upper bound,
available before initialization. It is not a native admission grant, current
free capacity, or memory reservation. Adapters combine it with their own byte
budgets; actual execution remains governed by native resource admission.
