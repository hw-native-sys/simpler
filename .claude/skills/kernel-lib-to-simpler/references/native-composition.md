# Native composition at the original entry boundary

Use this reference for an operator that also appears inside a fused layer entry. Start from the specified original operator/deploy and layer caller; an independently migrated implementation is a reusable component only after its source contract has been established.

## Reusable arithmetic, explicit bindings

Put native computation in a public helper or `Context` accepting the enclosing native runtime context, ordinary Tensor bindings and a logical rank. Keep the standalone `kernel_entry` as a thin wrapper. A fused layer entry calls those same helpers and retains its original internal Block/lane barriers. Do not reproduce the mathematics in a second layer implementation, load the original kernel-lib ELF through a trampoline, or clone hidden runtime argument arrays to emulate another entry.

Device-local Group scope can force an original inter-Device collective to cross native entry boundaries. In that case retain the shared arithmetic helpers and SRAM/GM intermediates, expose explicit publication/consumption phases through native orchestration, and document the mapping from each source entry/barrier to its phases. Preserve all source contributions, rank order, rounding and replicas. Host completion may coordinate those phases but may not compute intermediate payloads. A composite layer must invoke these same adapted phases and record their actual dispatches; never count a source-level stage as one native kernel when it has been decomposed.

One private byte arena can hold multiple named Tensor views. Record each field's offset, dtype, extent, logical owner and lifetime; validate the executing Core. Use ordinary views/factories for typed local fields. The arena's reserved extent is not a claim that each live tensor occupies the entire allocation. Distinguish original full collective replicas from unnecessary copies of unrelated owners' shards.

For the recorded l25 source, `hc_qa` encloses local preparation, statistics reduction, normalization, a 120-member hidden gather, QA projection/reduction and finalization. `window_q` encloses packet preparation/gather before Q projection; `window_kv` encloses KV projection and cache preparation. Scheduling their standalone helpers as separate Host tasks changes the source entry boundary.

## Placement changes are actual data edges

A layer may use balanced dense placement, geometry-preserving FA placement and a different balanced expert placement. Use one explicit contract per participating stage and preserve original logical rank/group order. Do not infer a field's location from another stage's mapping. Keep roots and subgroup affinity explicit.

Connect actual upstream device tensors to downstream views. If endpoints differ, lower the edge to native producer publication in shared home GM, readiness, consumer DMA to its own Core SRAM and acknowledgement before reuse. A Host may submit static transfer metadata and original private inputs/weights; it must not download and re-upload intermediate payloads or compute replacement outputs. Preserve a field/endpoint/byte-range ledger for the validation owner.

## Select the current arithmetic contract

For native LINX CPU mainline, read [native LINX CPU](native-linx-cpu.md) and the selected pin's implementation. Recheck native matrix type pairs, scale carriers, distinct accumulator operands, conversions and private Tile capacity. Prefer native instructions when supported and equivalent; establish the original platform's numerical order independently of an older adaptation or a matching API name. The original WSE MX dot-then-add contract needs explicit native matrix-plus-add at the recorded LINX pin.

### Earlier A2/A3 CPU findings

At the historical `01439aa` A2/A3 CPU target, mixed BF16/F32 regular matmul and FP8/FP4 MX matmul were unsupported type pairs. Losslessly upcasting BF16 operands to F32 retained their values for a true F32/F32 operation. Device-local exact FP4-to-E4M3 expansion retained all 16 values and original E8 scales. These are historical adaptations, not a limitation of the current LINX target. If the current target still needs an adaptation, establish it from its real implementation and preserve source panel order, packing, strides and rounding; never replace native matrix execution with scalar math.

That revision's scalar FP4 conversion uses an integer `-0` in its negative-zero branch. Do not assume code 8 preserves the sign: inspect the implementation and preserve `-0.f` or its exact encoded sign in the work-local adaptation. Do not alter shared ISA headers to hide the seam. Describe adaptations and their scope in the source handoff; numerical/protocol/capture acceptance belongs to the separate validation workflow.

## Guard-only launch adaptation

Record source launch width separately from active mathematical owners. A purely guarded entry may be omitted only after verifying that it returns before application tensor reads/writes or synchronization (ordinary entry/context binding is not computation). Preserve every active computation, required replica and barrier dependency, retaining in-entry barriers whenever their participants fit on one Device. Disclose unavoidable inter-Device entry decomposition and different invocation counts. This never permits dropping ready work or serializing independent reticles.

At kernel-lib `d5ea5eec`, standalone window QKV submits Q17 to64 owners and KV18 through the120-wide root, while KV18 returns outside its40-owner range. The Device-local adaptation launches64 Q owners and40 KV owners per communication phase:256 query PE entries plus three160-entry KV phases,736 native entries in total. Only the first KV phase performs quantization/projection; the others perform ordered sum and full-result gathering. Record actual per-phase counts, guard elision and all40 required sum replicas instead of claiming the old416-entry fused migration remains unchanged. Source unpack/Block work remains inside the Q entry. The chained variant has its own wider fused contract; do not apply the standalone shortcut to it.
