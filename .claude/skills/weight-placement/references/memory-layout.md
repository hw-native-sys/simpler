# Physical ledger

Record each persistent shard with a plan ID, layer, graph stage, tensor ID, slice, replica, group, rank, physical owner, memory domain, allocation ID, storage shape, dtype, encoding, scale grouping, address source, alignment and lifetime. Deterministic expansion is acceptable. The bundled renderer uses the [plan schema](placement-views.md) for one resident Local SRAM plan at a time.

## Account bytes

1. Keep logical elements, encoded payload, allocated bytes and incremental span separate. For a packed last dimension round each row up separately. A transpose can change the packed dimension. For explicit U8 storage of logical FP4, [2,3] needs two rows of two bytes each. Three flat bytes lose the second row boundary. Check physical byte capacity before charging the full padded shape. Allocation bytes must cover that shape. Leading alignment counts only in the incremental span. Include scale tails and duplicated scale groups.
2. Key an allocation by domain, owner and allocation ID. A repeated reference to the same allocation adds zero. Two replicas with the same offset on different owners both count. On a single owner, require proof of aliasing or disjoint lifetimes for intersections. When remapping, keep the source Core and ID on the shard. Reserve explicit IDs before assigning destination IDs so that moving two distinct allocations onto one Core never implies reuse.
3. Express all intervals in bytes as [start,end). Subtract the actual owner base to convert absolute to local offsets. A high-water end and the sum of occupied intervals answer different questions. Use their union for space consumed and interval complements for contiguous gaps. Only call a gap free if every other live region is known.
4. Follow platform alignment and actual group allocation policy. A common offset can be align(max of participating cursors, alignment). Independent packing usually underestimates this cost. Record any extra holes. Show overflows in full.
5. Include each reservation once. Separate local, Tile, shared GM and Sync domains with their respective sharing scopes. A nominal card total cannot cover a local overflow. Do not count GM once per Core.

## Address evidence

- **Trial** uses a stated origin, alignment, order and limits. The component independently packs each Core from offset zero, with a contiguous high reservation.
- **Deployment** requires matched per-shard local offsets and layout identity. Preserve explicit holes and differing allocation order. Omit duplicated views and emit reuse references. Never silently fill missing observed offsets with trial values.
- **Runtime** requires a matching run and actual read/write evidence. Keep run identity and observed ranges separately. Input reconstruction, layout import and a passed numerical fixture each verify different things.

The component models permanently resident, non-overlapping local allocations. Use an additional interval sweep for temporal reuse, explicit releases, double buffers, holes reserved in the middle, or heterogeneous domains. Process ends before starts at equal boundaries, count only simultaneously live distinct allocations, and track the maximum per owner. Keep this calculation separate from the resident chart. Unknown lifetimes cannot establish peak feasibility.

## Address order and weight growth

The reading order may count a high-offset embedding before a low-offset projection. Preserve both orders. Compute the complement of registered intervals within the usable range for each step. Exclude the platform reservation and count trial alignment once. Keep over-limit rows in full even when the drawn range is clipped.

For a known common weight region, consider **all** resident allocations, including later steps. Use the same occupied interval `[start - gap, end)` as the capacity sweep. A workspace starting exactly at the region end can own alignment padding inside the region. Imported address holes carry zero alignment charge. Start at the region base or the last occupied end intersecting the region, whichever is higher. Align that offset upward and clamp the distance to the exclusive region end at zero. This measures contiguous append space under the stated alignment. It excludes earlier holes and free space beyond a fixed workspace. Omit this metric for unknown or owner-specific bounds unless a custom adapter models them.
