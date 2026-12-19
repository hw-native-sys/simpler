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
