# WSE hardware view

Draw physical resources, capacity and connectivity. A change in model, token count or execution stage must leave a fixed topology intact.

## Resolve scope before arithmetic

Use one record for the diagram and all derived totals. Label every quantity by scope. For an explicit target, preserve the user's values. For a selected simulator configuration, read its actual fields and identify its path. Report discrepancies separately. Only fill missing budget fields with labeled assumptions.

- The [assumed card budget](../assets/wse-hardware-defaults.json) is a design fallback. Its 36 Cores are already a card total, giving 144 PEs. Its GM budget is 64 GB (64,000,000,000 bytes). The Device count alone does not establish a physical row or column layout.
- For wsesim, read the selected JSON. In this repository see `src/wse/platform/config/default_simulation.json` and `tests/st/wse/configs/README.md`. Interpret `hardware.core_count` per Device (reticle), `pe_per_core` per Core and `global_memory_bytes` once per GM domain. Confirm how many Devices are instantiated. `devices_per_gm_domain` describes sharing. Do not multiply a card total again.
- A full four-Device domain with 36 Cores per Device and four PEs per Core gives 144 Cores, 576 PEs and one shared 64 GiB GM (68,719,476,736 bytes). The explicitly selected `tests/st/wse/configs/l25_c1_reuse_30core.json` gives 120 Cores and 480 PEs for four Devices. A requested 120-Core card alone implies neither that file nor its memory sizes.
- Preserve decimal GB and binary GiB. Use bytes for comparisons. Accept explicit zero reserves. Local bytes available per Core equal capacity minus the platform reserve. A 100 MiB Core with 256 KiB reserved has 99.75 MiB available before code, stack and buffers. Tile storage is separate. Check kernel and calendar sync partitions against their owning Device's Sync SRAM. If a supplied total invalidates the split, mark the split unknown.

## Draw and check

1. Place Host above the card with initialization and any return direction. Show the card boundary, Core and PE totals and known reticle boundaries. Verify that group counts sum to the card total. Draw a physical matrix only with evidence of its rows and columns.
2. Use the actual owner table for noncontiguous IDs and remapped groups. Check that each physical Core appears once in the topology. For contiguous homogeneous Cores use two representative columns for Core 0 and Cores 1 through N−1. With one Core draw one column. With sparse IDs use an actual representative and the remaining ID sets. The enlarged views add no Cores to the total.
3. Within each column show PE boxes, a separate dashed Tile box with slots and total capacity per Core, a two-way local access arrow and a solid Local SRAM box. Each Core has its own SRAM. Put reserves in the caption.
4. Connect both columns to the NoC bus, then branch to Sync SRAM and the GM interface. Draw one external GM box per domain with its capacity and a short line giving sharing scope and typical KV use. Use GM consistently for storage called `bailu` in source. Count the shared capacity once.
5. Label evidence, budget assumptions and unknowns. Exclude task colors, participating or idle Core sets, query and head allocation and phase selectors, including tooltips. Verify connectors and labels at desktop and narrow widths. Keep the topology independent of graph controls.
