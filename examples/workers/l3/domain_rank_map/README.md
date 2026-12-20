# domain_rank_map — what a communication domain hands each chip

The reference for querying domain members with `member(rank)` and declaring
target-side context binding with `TaskArgs.add_domain_context`. Three chips, two overlapping
domains, and a first pass that submits **no tasks at all** — it allocates both
domains and inspects the handles, so you can see exactly what
`orch.allocate_domain` returns before any kernel muddies the picture.

```text
even = workers [0, 2]
tail = workers [1, 2]        # chip 2 is in both
```

## What this exercises

| Property of the domain handle | Asserted here |
| ----------------------------- | ------------- |
| **`domain_rank` is dense and follows `workers` order** | `even` gives chip 0 → rank 0 and chip 2 → rank 1; `tail` gives chip 1 → rank 0 and chip 2 → rank 1. A chip's rank is per domain, not global — chip 2 is rank 1 in both, chip 0 is rank 0 in one and absent from the other. |
| **A non-member chip is absent** | With the default global device ranks, the set of global device ranks in `tail.members` is exactly {1, 2}. |
| **Overlapping domains carve separate buffers** | Chip 2 has distinct Buffer identities and independent scratch contents in its two domains. |
| **Domain context binding** | Bind the handle and rank with TaskArgs.add_domain_context; the selected L2 resolves its context before kernel execution. |
| **Two lifetime styles** | The inspection pass allocates both domains and releases them in a `finally` via `handle.release()`; the reduce pass uses `with orch.allocate_domain(...) as handle`. |

After the inspection pass, each domain runs its own small allreduce — in its
**own `worker.run()`**, so chip 2 never juggles two collectives at once. Both
domains are live simultaneously only during the inspection pass, which runs no
collective; `dual_domain_overlap` drives real work through two overlapping
domains and likewise gives each its own run. The ranks within each allreduce
are one `submit_next_level_group`, so every peer that participates in the
device barrier is dispatched as a complete set.

## Run

```bash
# Simulation (3 chips)
python examples/workers/l3/domain_rank_map/main.py -p a2a3sim -d 0-2

# Hardware (3 chips)
python examples/workers/l3/domain_rank_map/main.py -p a2a3 -d 0-2
```

Or as a scene test — `a2a3sim`, `a2a3`, and `a5sim` are marked (the pytest
path calls `run()` directly, so it is not limited by `main()`'s `--platform`
choices):

```bash
pytest examples/workers/l3/domain_rank_map --platform a2a3sim
```

Exactly three devices are required. The kernels are borrowed from
`../dual_domain_overlap/kernels/` rather than duplicated.

## Verification

Two independent checks, both required to pass:

1. **Structural** — the rank and membership maps, distinct Buffer identities,
   and independent scratch contents described above.
2. **Numerical** — each domain's allreduce output equals the sum of its own
   members' inputs, within `1e-3`. This is what proves data moved *only*
   among a domain's participants: chip 1's contribution must not appear in
   `even`'s result.

## File structure

```text
domain_rank_map/
├── main.py
├── test_domain_rank_map.py
└── README.md
```

On Linux, A3 and A3 simulation default to Direct MPI. Device-domain
execution on A2 requires the CLI option --l2-transport mailbox.
