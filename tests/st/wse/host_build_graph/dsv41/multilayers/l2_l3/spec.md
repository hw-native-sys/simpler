# Resident L2 and L3

The caller supplies an initialized direct Worker, the two builds, layer 2
and 3 inputs and an acceptance callback. Both layers plan in one SRAM batch
with independent weights, per-core workspaces, build directories and capture
prefixes. Each layer submits one complete graph. The Host calls
`deploy` with the results of `full.build_full` and `reuse.build_reuse`.
There is no pair Entry. L3 takes its activation from the layer 3 request.

## Short handoff

The L2 and L3 entries have 2,157 and 1,983 tensors respectively and no
scalars. The table uses zero-based slots. The reader uses its own front
end, window and FA page copies.

| Field | L2 slots | L3 slots | Lifetime |
| ----- | -------- | -------- | -------- |
| Main pool | 360 | 360 | Cache owns the GM update and keeps it through reader completion |
| Four main page tables | 1859–1862 | 1963–1966 | Same U32[2] allocation on each of cores 0–3 |
| Eight FA page copies | 2055–2062 | 1967–1974 | Each layer initializes its own four-byte page number per primary |
| Eight selection roots | 2069–2076 | None | K138 produces these for acceptance and readback |
| 80 FA headers | 2077–2156 | 1975–1982 | Eight local prefixes are read directly by K134 in both layers |

The 13 retained roots comprise one GM pool, four page tables and eight
selection roots. Together with the 80 local headers they occupy 93
protected ranges. Each selection root and local header is a contiguous
U8[2052] tensor. The first signed 32-bit word
holds the count. The next words carry ordered IDs and the unused tail stays
at −1. The primary for token t is half 0, lane 1. Its prefix occupies
8, 8, 12, 12, 16, 16, 20 and 20 bytes in token order. The batch reserves
the four page tables and all 88 selection allocations including their
128-byte alignment tails. These 92 extents occupy 192,000 bytes in total.

## Acceptance and retirement

Both registrations are planned in the same batch. `reuse.prepare_c2`
binds the original pool, pages and Scan headers before either Run starts.
`FullSession.launch` waits and settles the cache updates. `FullSession.close`
retires the registration before acceptance. The callback exports and checks
the terminal fields. The current unused receipt authorizes the reader
once. After
`full.require_acceptance`, the Host marks the receipt consumed, checks the
live allocations and calls `reuse.submit_reuse`, which waits for L3. The caller finishes
readback before closing the returned binding. Shared allocations become
available for reuse after the batch closes.

Failure rolls back through the shared batch, including the registration of
an unlaunched reader. A failed reader leaves the receipt consumed.
A nonterminal timeout allows one further wait on the same Run. Unconfirmed
reclamation quarantines the Worker. When unregister fails, the Worker retains the handle and diagnostic until
teardown. No further C2 preparation can start on that Worker.

The acceptance record covers the eight selection roots. A same-core header
substitution during reader planning is outside that record. A substitute
with the same shape can reach launch. Only an external check intercepted
it in the negative probe.

The resident test checks entry arguments and reads back the headers at
both completion boundaries. It exercises overwrite rejection before and
during the reader Run and after readback. These checks do not establish
continuous protection against an arbitrary writer.
