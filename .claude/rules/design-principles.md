# Design principles

Apply these principles when designing or changing Simpler. For the behavior
that callers can rely on, start with the [execution model](../../docs/execution-model.md)
and follow the affected interface's contract.

1. **Preserve program semantics.** An optimization must preserve observable
   results, side effects, ordering guarantees and errors. Treat a change to
   any of these as an explicit contract change.
2. **Make responsibility clear.** Assign each obligation to the party that
   has the information and control to meet it. Identify any transfer of
   responsibility and its impact on existing callers.
3. **Minimize restrictions.** Justify a new rejection, wait or caller
   requirement with a concrete correctness, resource or hardware constraint.
   Preserve [asynchronous submission](../../docs/execution-model.md#what-can-overlap)
   where the contract lets the caller decide when to wait.
   Keep temporary implementation limits out of the caller's obligations.
4. **Respect layer boundaries.** Rely on information provided by the
   interface. If a decision needs knowledge held by another layer, make
   that information explicit or keep the decision with its owner.
5. **Keep the design simple.** Prefer one place to enforce each invariant.
   Reconsider the interface before adding state, modes or parallel paths
   that must stay in sync.
6. **Evaluate the actual outcome.** Judge a change against the intended
   workload and its success criterion. Account for costs moved to other
   stages, resources or callers.
7. **Build the graph for the current run.** A [Calendar hit](../../docs/execution-model.md#what-a-new-submission-executes)
   can reuse scheduling decisions. Never substitute a previous run's
   graph for the output of a new Host orchestration.
8. **Separate launch inputs from execution state.** Prefer passing read-only
   data in the [launch arguments](../../docs/execution-model.md#launch-data-and-execution-state)
   where supported. Identify what each execution writes and when that
   storage becomes safe to reuse.
9. **Keep diagnostics optional.** Required ordering, error propagation and
   resource retirement must work [with DFX disabled](../../docs/execution-model.md#errors-and-cancellation).
   Keep scheduler selection independent of diagnostic flags.
10. **Keep upper-layer behavior independent of the platform.** Define one
    contract per execution mode, Program or Kernel, across all platforms.
    This applies to public APIs, Worker and run handles, and every L3+
    scheduler and transport. Admission, completion, result delivery, error
    ownership, cancellation, teardown and recovery must follow the mode,
    ownership and explicit resource state. Never branch on a platform name,
    chip generation or runtime alias to select these semantics.

    Keep device operations and hardware workarounds in the backend. A
    backend can report a concrete capability, limit or completion proof.
    A capability must describe what the caller can rely on, independently
    of which platform provides it. If a required guarantee is unavailable,
    reject the operation explicitly. Test the same observable contract on
    each supported backend, including failure and cleanup.
