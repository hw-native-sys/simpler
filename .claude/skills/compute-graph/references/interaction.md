# Local expansion

Treat a call as a labeled frame with ordered input and output ports. In the graph model, edges refer to the stable port IDs of that invocation. Collapsing hides the internal graph only. Do not remove the frame, the incident edges, the original input, or the other branches. Separate logical IDs, call IDs and SVG element IDs.

## Embed the helper

Inline the contents of [local-expansion.js](../assets/local-expansion.js) once in an ordinary script. Embed the selected [operator templates](operators.md) once. The host controls the graph layout, ordered port bindings and edge routing. Use a unique root ID and stable, document-safe call IDs. Each open region remains inside its own frame.

```html
<section id="layer-7">
  <details id="norm" data-call="pre-attn" data-op="rmsnorm">
    <summary>RMSNorm · X, gamma → Y</summary>
    <div data-body></div>
  </details>
  <details data-call="self-attention">
    <summary>Self-Attention</summary>
    <div data-body>…tensor operations and nested calls…</div>
  </details>
</section>
```

Call `const view = bindGraphFrames(root)` once after inserting the markup. The default vertical router connects the bottom center of a source to the top center of its target. Give each frame a persistent ID and add paths such as `<path data-from="x" data-to="norm" marker-end="url(#arrow)"/>` to an absolutely positioned SVG overlay sized to its relatively positioned graph. Define the arrow marker, set fill to none, set a visible stroke and disable pointer events on the overlay. Leave a gap between adjacent rows. For more than one input, use distinct anchor elements above the frame. For residual lanes and nonvertical edges supply a custom router as the second argument. The helper populates operator bodies and namespaces their SVG arrow markers. Author composite bodies directly with nested frames and terminal operations. Reserve data-op for a matching mathematical template. Never put a scalar derivation in an expandable tensor frame.

- Keep both the summary and outline visible. Use native details without a shared name. Enter, Space or a click on the summary toggles that invocation. Keep separate direct-view links outside the toggle. Retain title and child focus indicators. Do not assign a global expansion flag by operation type.
- Bind each external producer to its ordered input port and map outgoing ports to the actual child results. For RMSNorm bind X to both the square and the late multiply. Bind gamma only to the last multiply. The skip path must still point to the original X. Opening one of two RMSNorm calls must not expand the other.
- Use normal flow for frame height. For custom SVG overlays, implement `routeEdges(root)` by measuring the currently visible port rectangles relative to the overlay, recomputing bend points around frame bounds and updating existing paths. Keep the overlay absolutely positioned so it cannot resize its own container. Use scrolling inside wide formulas. Do not scale text down to fit a phone.
- Save `view.snapshot()` per graph and layer before leaving for a standalone view. Restore with `view.restore(ids)` after re-entry. A hidden child retains its own state when its parent closes. Use `view.expandAll()` to open composite frames and `view.restore([])` to collapse them. Call `view.destroy()` before removing a view.
- Test each visible state at desktop and mobile widths. Compare the external edge IDs, input order and producer IDs before and after toggling. Check two calls of the same type, a collapsed sibling, a previously expanded child, back navigation, marker references, link targets, keyboard focus and overflow.
